import 'dart:convert';
import 'dart:math';
import 'dart:typed_data';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:onnxruntime/onnxruntime.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:http/http.dart' as http;

class OfflinePredictionResult {
  final int classId;
  final String className;
  final String category;
  final double confidence;
  final double confidencePercentage;
  final double entropy;
  final double margin;
  final List<Map<String, dynamic>> top5;
  final double latencyMs;
  final String? readabilityWarning;
  final Map<String, int>? boundingBox;
  final Uint8List? croppedBytes;
  final bool isOffline;

  OfflinePredictionResult({
    required this.classId,
    required this.className,
    required this.category,
    required this.confidence,
    required this.confidencePercentage,
    required this.entropy,
    required this.margin,
    required this.top5,
    required this.latencyMs,
    this.readabilityWarning,
    this.boundingBox,
    this.croppedBytes,
    this.isOffline = true,
  });

  Map<String, dynamic> toJson() {
    return {
      'class_id': classId,
      'class_name': className,
      'category': category,
      'confidence': confidence,
      'confidence_percentage': confidencePercentage,
      'entropy': entropy,
      'margin': margin,
      'top5': top5,
      'latency_ms': latencyMs,
      'readability_warning': readabilityWarning,
      'bounding_box': boundingBox,
      'is_offline': isOffline,
    };
  }
}

class OfflineInferenceService {
  static final OfflineInferenceService _instance = OfflineInferenceService._internal();
  factory OfflineInferenceService() => _instance;
  OfflineInferenceService._internal();

  OrtSession? _session;
  Map<int, String> _classes = {};
  Map<int, String> _categories = {};
  bool _isInitialized = false;
  bool _isLoading = false;

  // Normalization parameters matching PyTorch model
  static const List<double> _mean = [0.3337, 0.3064, 0.3171];
  static const List<double> _std = [0.2672, 0.2564, 0.2629];
  static const int _inputSize = 48;

  bool get isInitialized => _isInitialized;

  Future<void> initialize() async {
    if (_isInitialized || _isLoading) return;
    _isLoading = true;

    try {
      // 1. Initialize ONNX runtime environment
      OrtEnv.instance.init();

      // 2. Load classes & taxonomy metadata
      final metaString = await rootBundle.loadString('assets/models/gtsrb_metadata.json');
      final metaJson = json.decode(metaString) as Map<String, dynamic>;
      final classesJson = metaJson['classes'] as Map<String, dynamic>;
      final categoriesJson = metaJson['categories'] as Map<String, dynamic>;

      _classes = classesJson.map((k, v) => MapEntry(int.parse(k), v.toString()));
      _categories = categoriesJson.map((k, v) => MapEntry(int.parse(k), v.toString()));

      // 3. Load ONNX model bytes and create session
      final sessionOptions = OrtSessionOptions();
      final modelData = await rootBundle.load('assets/models/traffic_sign_model.onnx');
      final modelBytes = modelData.buffer.asUint8List();
      _session = OrtSession.fromBuffer(modelBytes, sessionOptions);

      _isInitialized = true;
      print('[OfflineInference] Successfully initialized on-device ONNX GTSRB model.');
    } catch (e) {
      print('[OfflineInference] Failed to initialize on-device ONNX model: $e');
    } finally {
      _isLoading = false;
    }
  }

  /// Run on-device inference on raw image bytes (JPEG / PNG / camera snapshot)
  Future<OfflinePredictionResult?> predictImage(Uint8List imageBytes, {String source = "offline_gallery"}) async {
    if (!_isInitialized) {
      await initialize();
      if (!_isInitialized) return null;
    }

    final stopwatch = Stopwatch()..start();

    // 1. Decode image with pure Dart image library
    final originalImage = img.decodeImage(imageBytes);
    if (originalImage == null) return null;

    // 2. Candidate sign detection or center crop
    final candidateCrop = _detectOrCropSign(originalImage);

    // 3. Resize to 48x48
    final resized = img.copyResize(
      candidateCrop.image,
      width: _inputSize,
      height: _inputSize,
      interpolation: img.Interpolation.linear,
    );

    // 4. Preprocess to Float32 tensor [1, 3, 48, 48] planar format with PyTorch normalization
    final inputTensorData = _preprocessToTensor(resized);

    // 5. Run ONNX Session
    final runOptions = OrtRunOptions();
    final inputOrt = OrtValueTensor.createTensorWithDataList(
      inputTensorData,
      [1, 3, _inputSize, _inputSize],
    );

    final outputs = _session!.run(runOptions, {'input': inputOrt});
    inputOrt.release();
    runOptions.release();

    if (outputs.isEmpty || outputs[0] == null) return null;

    // 6. Extract raw logits [1, 43]
    final rawOutput = outputs[0]!.value as List;
    final List<double> logits = (rawOutput[0] as List).map((v) => (v as num).toDouble()).toList();

    // 7. Compute Softmax probabilities
    final probs = _softmax(logits);

    // 8. Find top-1 and top-5 classes
    final indexedProbs = List.generate(probs.length, (i) => MapEntry(i, probs[i]))
      ..sort((a, b) => b.value.compareTo(a.value));

    final topClassId = indexedProbs.first.key;
    final topConfidence = indexedProbs.first.value;
    final topClassName = _classes[topClassId] ?? "Unknown Sign";
    final topCategory = _categories[topClassId] ?? "General";

    // Shannon Entropy: H = -sum(p * log2(p))
    double entropy = 0.0;
    for (final p in probs) {
      if (p > 1e-9) {
        entropy -= p * (log(p) / ln2);
      }
    }

    // Prediction Margin: top1 - top2
    final secondConfidence = indexedProbs.length > 1 ? indexedProbs[1].value : 0.0;
    final margin = topConfidence - secondConfidence;

    // Build Top-5 list
    final top5 = indexedProbs.take(5).map((e) {
      return {
        'class_id': e.key,
        'class_name': _classes[e.key] ?? 'Unknown',
        'category': _categories[e.key] ?? 'General',
        'probability': double.parse(e.value.toStringAsFixed(4)),
        'percentage': double.parse((e.value * 100).toStringAsFixed(2)),
      };
    }).toList();

    // Uncertainty evaluation
    String? warning;
    if (topConfidence < 0.65 || entropy > 1.80 || margin < 0.25) {
      warning = "Traffic sign detected, but recognition is uncertain.";
    }

    // --- Traffic-Sign-Only Validation Gate (Offline) ---
    // Compute HSV-based traffic sign color ratio from the original image crop
    final colorRatio = _computeSignColorRatio(candidateCrop.image);
    if (colorRatio < 0.025 && topConfidence < 0.60) {
      // Neither the color profile nor the CNN confidence supports a traffic sign
      return null; // Caller should display "It's not a traffic sign."
    }
    // ---------------------------------------------------

    stopwatch.stop();
    final latencyMs = stopwatch.elapsedMilliseconds.toDouble();

    // Encode cropped sign thumbnail for local storage and UI
    final croppedJpeg = Uint8List.fromList(img.encodeJpg(candidateCrop.image, quality: 80));

    final result = OfflinePredictionResult(
      classId: topClassId,
      className: topClassName,
      category: topCategory,
      confidence: topConfidence,
      confidencePercentage: double.parse((topConfidence * 100).toStringAsFixed(2)),
      entropy: double.parse(entropy.toStringAsFixed(4)),
      margin: double.parse(margin.toStringAsFixed(4)),
      top5: top5,
      latencyMs: latencyMs,
      readabilityWarning: warning,
      boundingBox: candidateCrop.box,
      croppedBytes: croppedJpeg,
      isOffline: true,
    );

    // Save prediction record into persistent local history
    await _saveLocalHistoryRecord(result, source, croppedJpeg);

    return result;
  }

  /// Converts 48x48 img.Image to normalized [1, 3, 48, 48] CHW Float32List
  Float32List _preprocessToTensor(img.Image image) {
    final tensor = Float32List(1 * 3 * _inputSize * _inputSize);
    final planeSize = _inputSize * _inputSize;

    for (int y = 0; y < _inputSize; y++) {
      for (int x = 0; x < _inputSize; x++) {
        final pixel = image.getPixel(x, y);
        final r = pixel.r / 255.0;
        final g = pixel.g / 255.0;
        final b = pixel.b / 255.0;

        final idx = y * _inputSize + x;
        // Channel 0: Red
        tensor[idx] = (r - _mean[0]) / _std[0];
        // Channel 1: Green
        tensor[planeSize + idx] = (g - _mean[1]) / _std[1];
        // Channel 2: Blue
        tensor[2 * planeSize + idx] = (b - _mean[2]) / _std[2];
      }
    }
    return tensor;
  }

  /// Numerically stable softmax
  List<double> _softmax(List<double> logits) {
    final maxLogit = logits.reduce(max);
    final exps = logits.map((l) => exp(l - maxLogit)).toList();
    final sumExps = exps.reduce((a, b) => a + b);
    return exps.map((e) => e / sumExps).toList();
  }

  /// Color & geometric traffic sign candidate detection
  _CropResult _detectOrCropSign(img.Image src) {
    final w = src.width;
    final h = src.height;

    // Look for circular / octagonal / triangular red or blue regions
    int minX = w, minY = h, maxX = 0, maxY = 0;
    int signPixelCount = 0;

    final step = max(1, (w / 120).floor());
    for (int y = 0; y < h; y += step) {
      for (int x = 0; x < w; x += step) {
        final p = src.getPixel(x, y);
        final r = p.r;
        final g = p.g;
        final b = p.b;

        // Traffic sign colors:
        // Red regulatory: high R, low G, low B
        final isRed = (r > 130 && r > g * 1.35 && r > b * 1.35);
        // Blue mandatory: high B, low R
        final isBlue = (b > 120 && b > r * 1.25 && b > g * 1.10);
        // Yellow/Amber caution: high R & G, low B
        final isYellow = (r > 150 && g > 130 && b < 100);

        if (isRed || isBlue || isYellow) {
          signPixelCount++;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    final boxW = maxX - minX;
    final boxH = maxY - minY;

    // If a coherent traffic sign bounding box was found (size > 15% and < 95% of view)
    if (signPixelCount > 30 && boxW > w * 0.12 && boxH > h * 0.12 && boxW < w * 0.98 && boxH < h * 0.98) {
      // Add 8% margin around detected sign
      final padX = (boxW * 0.08).round();
      final padY = (boxH * 0.08).round();
      final cropX = max(0, minX - padX);
      final cropY = max(0, minY - padY);
      final cropW = min(w - cropX, boxW + 2 * padX);
      final cropH = min(h - cropY, boxH + 2 * padY);

      final cropped = img.copyCrop(src, x: cropX, y: cropY, width: cropW, height: cropH);
      return _CropResult(
        image: cropped,
        box: {'x': cropX, 'y': cropY, 'w': cropW, 'h': cropH, 'frame_w': w, 'frame_h': h},
      );
    }

    // Fallback: Center 75% Reticle Crop
    final reticleW = (w * 0.75).round();
    final reticleH = (h * 0.75).round();
    final startX = ((w - reticleW) / 2).round();
    final startY = ((h - reticleH) / 2).round();

    final centerCropped = img.copyCrop(src, x: startX, y: startY, width: reticleW, height: reticleH);
    return _CropResult(
      image: centerCropped,
      box: {'x': startX, 'y': startY, 'w': reticleW, 'h': reticleH, 'frame_w': w, 'frame_h': h},
    );
  }

  /// Calculates ratio of traffic sign colors (red, blue, yellow) in an image patch
  double _computeSignColorRatio(img.Image image) {
    final totalPixels = image.width * image.height;
    if (totalPixels == 0) return 0.0;

    int signPixels = 0;
    final step = max(1, (image.width / 60).floor());
    int sampled = 0;

    for (int y = 0; y < image.height; y += step) {
      for (int x = 0; x < image.width; x += step) {
        sampled++;
        final p = image.getPixel(x, y);
        final r = p.r;
        final g = p.g;
        final b = p.b;

        final isRed = (r > 120 && r > g * 1.3 && r > b * 1.3);
        final isBlue = (b > 110 && b > r * 1.2 && b > g * 1.05);
        final isYellow = (r > 140 && g > 120 && b < 100);

        if (isRed || isBlue || isYellow) {
          signPixels++;
        }
      }
    }

    if (sampled == 0) return 0.0;
    return signPixels / sampled;
  }

  // --- Local Offline History & Cloud Synchronization ---

  static const String _historyKey = 'offline_prediction_history_v1';

  Future<void> _saveLocalHistoryRecord(
    OfflinePredictionResult res,
    String source,
    Uint8List thumbnailBytes,
  ) async {
    try {
      final prefs = await SharedPreferences.getInstance();
      final rawList = prefs.getStringList(_historyKey) ?? [];

      final record = {
        'client_id': '${DateTime.now().millisecondsSinceEpoch}_${Random().nextInt(9999)}',
        'timestamp': DateTime.now().toUtc().toIsoformat(),
        'source': source,
        'predicted_class_id': res.classId,
        'predicted_class_name': res.className,
        'category': res.category,
        'confidence': res.confidence,
        'entropy': res.entropy,
        'margin': res.margin,
        'latency_ms': res.latencyMs,
        'is_offline': true,
        'synced': false,
        'top5': res.top5,
        'thumbnail_base64': base64Encode(thumbnailBytes),
      };

      rawList.insert(0, json.encode(record));
      // Keep up to 200 local offline history records
      if (rawList.length > 200) {
        rawList.removeLast();
      }
      await prefs.setStringList(_historyKey, rawList);
    } catch (e) {
      print('[OfflineInference] Error saving local history: $e');
    }
  }

  Future<List<Map<String, dynamic>>> getLocalHistory() async {
    final prefs = await SharedPreferences.getInstance();
    final rawList = prefs.getStringList(_historyKey) ?? [];
    return rawList.map((str) => json.decode(str) as Map<String, dynamic>).toList();
  }

  Future<int> getUnsyncedCount() async {
    final history = await getLocalHistory();
    return history.where((r) => r['synced'] == false).length;
  }

  Future<Map<String, dynamic>> syncWithCloud(String baseUrl) async {
    final prefs = await SharedPreferences.getInstance();
    final rawList = prefs.getStringList(_historyKey) ?? [];
    if (rawList.isEmpty) return {'status': 'EMPTY', 'synced_count': 0};

    final allRecords = rawList.map((str) => json.decode(str) as Map<String, dynamic>).toList();
    final unsynced = allRecords.where((r) => r['synced'] == false).toList();

    if (unsynced.isEmpty) {
      return {'status': 'ALREADY_SYNCED', 'synced_count': 0};
    }

    try {
      final payload = {
        'client_name': 'Android Traffic Sign AI',
        'records': unsynced.map((r) {
          return {
            'client_id': r['client_id'],
            'timestamp': r['timestamp'],
            'source': r['source'] ?? 'offline_sync',
            'predicted_class_id': r['predicted_class_id'],
            'predicted_class_name': r['predicted_class_name'],
            'category': r['category'] ?? 'General',
            'confidence': r['confidence'],
            'entropy': r['entropy'] ?? 0.0,
            'margin': r['margin'] ?? 0.0,
            'latency_ms': r['latency_ms'] ?? 0.0,
            'top5': r['top5'],
          };
        }).toList(),
      };

      final response = await http.post(
        Uri.parse('$baseUrl/api/sync/predictions'),
        headers: {'Content-Type': 'application/json'},
        body: json.encode(payload),
      ).timeout(const Duration(seconds: 15));

      if (response.statusCode == 200) {
        final resData = json.decode(response.body) as Map<String, dynamic>;

        // Mark local records as synced
        final updatedList = allRecords.map((r) {
          if (r['synced'] == false) {
            r['synced'] = true;
          }
          return json.encode(r);
        }).toList();

        await prefs.setStringList(_historyKey, updatedList);
        return {
          'status': 'SUCCESS',
          'synced_count': resData['synced_count'] ?? unsynced.length,
          'duplicates_ignored': resData['duplicates_ignored'] ?? 0,
        };
      } else {
        return {'status': 'ERROR', 'code': response.statusCode};
      }
    } catch (e) {
      return {'status': 'FAILED', 'error': e.toString()};
    }
  }

  void dispose() {
    _session?.release();
    OrtEnv.instance.release();
    _isInitialized = false;
  }
}

class _CropResult {
  final img.Image image;
  final Map<String, int> box;
  _CropResult({required this.image, required this.box});
}

extension on DateTime {
  String toIsoformat() => toIso8601String();
}
