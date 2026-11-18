import 'dart:convert';
import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:provider/provider.dart';
import '../services/api_service.dart';
import '../services/offline_inference_service.dart';

class CameraRecognitionScreen extends StatefulWidget {
  const CameraRecognitionScreen({super.key});

  @override
  State<CameraRecognitionScreen> createState() => _CameraRecognitionScreenState();
}

class _CameraRecognitionScreenState extends State<CameraRecognitionScreen> {
  final ImagePicker _picker = ImagePicker();
  Uint8List? _imageBytes;
  String? _imageName;
  bool _enhance = true;
  bool _loading = false;
  bool _isOfflineMode = false;
  String? _error;
  Map<String, dynamic>? _predictionResult;

  Map<String, dynamic> _formatOfflineResult(OfflinePredictionResult off) {
    return {
      'is_offline': true,
      'original_prediction': {
        'class_id': off.classId,
        'class_name': off.className,
        'category': off.category,
        'confidence': off.confidence,
        'confidence_percentage': off.confidencePercentage,
        'entropy': off.entropy,
        'margin': off.margin,
        'top5': off.top5,
      },
      'image_quality': {
        'readability_score': (off.confidence * 100).round(),
        'insufficient_for_recognition': off.confidence < 0.25,
        'blur_score': 0,
        'contrast_score': 0,
      },
      'readability_warning': off.readabilityWarning,
      'enhanced_prediction': null,
      'prediction_comparison': null,
      'enhanced_image_base64': null,
    };
  }

  Future<void> _pickImage(ImageSource source) async {
    setState(() {
      _error = null;
      _predictionResult = null;
    });

    try {
      final XFile? file = await _picker.pickImage(
        source: source,
        maxWidth: 1024,
        maxHeight: 1024,
        imageQuality: 85,
      );

      if (file != null) {
        final bytes = await file.readAsBytes();
        setState(() {
          _imageBytes = bytes;
          _imageName = file.name;
        });
        _runInference();
      }
    } catch (e) {
      setState(() => _error = 'Camera/Gallery error: $e');
    }
  }

  Future<void> _runInference() async {
    if (_imageBytes == null) return;
    setState(() {
      _loading = true;
      _error = null;
    });

    final api = Provider.of<ApiService>(context, listen: false);
    final offlineService = Provider.of<OfflineInferenceService>(context, listen: false);

    // If offline mode is enabled or forceOffline is set
    if (_isOfflineMode || api.forceOffline) {
      try {
        final off = await offlineService.predictImage(_imageBytes!, source: 'offline_gallery');
        if (off != null) {
          setState(() {
            _predictionResult = _formatOfflineResult(off);
          });
          return;
        } else {
          setState(() {
            _predictionResult = {
              'status': 'NOT_A_TRAFFIC_SIGN',
              'is_traffic_sign': false,
              'message': "It's not a traffic sign.",
              'original_prediction': null,
            };
          });
        }
      } catch (e) {
        setState(() => _error = 'On-device ONNX inference failed: $e');
      } finally {
        setState(() => _loading = false);
      }
      return;
    }

    try {
      final res = await api.predictImageBytes(
        _imageBytes!,
        _imageName ?? 'traffic_sign.jpg',
        enhance: _enhance,
        source: 'android_camera',
      );
      setState(() => _predictionResult = res);
    } catch (e) {
      // Automatic fallback to on-device ONNX when cloud API is unreachable
      try {
        final off = await offlineService.predictImage(_imageBytes!, source: 'offline_fallback');
        if (off != null) {
          setState(() {
            _predictionResult = _formatOfflineResult(off);
            _error = 'Cloud unreachable (automatically performed on-device ONNX inference)';
          });
          return;
        } else {
          setState(() {
            _predictionResult = {
              'status': 'NOT_A_TRAFFIC_SIGN',
              'is_traffic_sign': false,
              'message': "It's not a traffic sign.",
              'original_prediction': null,
            };
            _error = 'Cloud unreachable (on-device validation evaluated)';
          });
          return;
        }
      } catch (_) {}
      setState(() => _error = e.toString().replaceAll('Exception: ', ''));
    } finally {
      setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF090D16),
      appBar: AppBar(
        backgroundColor: const Color(0xFF0F172A),
        title: const Text('Camera Sign Recognition', style: TextStyle(fontSize: 16, color: Colors.white, fontWeight: FontWeight.bold)),
        actions: [
          IconButton(
            tooltip: _isOfflineMode ? 'Switch to Cloud Online' : 'Switch to On-Device Offline',
            icon: Icon(
              _isOfflineMode ? Icons.wifi_off : Icons.cloud_done,
              color: _isOfflineMode ? Colors.orangeAccent : Colors.greenAccent,
            ),
            onPressed: () {
              setState(() => _isOfflineMode = !_isOfflineMode);
              if (_imageBytes != null) _runInference();
            },
          ),
          Row(
            children: [
              const Text('Dual', style: TextStyle(fontSize: 11, color: Colors.white70)),
              Switch(
                value: _enhance,
                onChanged: (val) {
                  setState(() => _enhance = val);
                  if (_imageBytes != null) _runInference();
                },
                activeThumbColor: const Color(0xFF0C8EE9),
              ),
            ],
          ),
        ],
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Model Status Bar
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
              margin: const EdgeInsets.only(bottom: 12),
              decoration: BoxDecoration(
                color: const Color(0xFF131B2E),
                borderRadius: BorderRadius.circular(10),
                border: Border.all(
                  color: _isOfflineMode ? Colors.orangeAccent.withValues(alpha: 0.4) : const Color(0xFF1E293B),
                ),
              ),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Row(
                    children: [
                      Icon(
                        _isOfflineMode ? Icons.offline_bolt : Icons.check_circle,
                        size: 14,
                        color: _isOfflineMode ? Colors.orangeAccent : Colors.greenAccent,
                      ),
                      const SizedBox(width: 6),
                      Text(
                        _isOfflineMode
                            ? 'Mode: On-Device ONNX (Offline)'
                            : 'Mode: Cloud PyTorch API (98.38% Acc)',
                        style: TextStyle(
                          color: _isOfflineMode ? Colors.orangeAccent : Colors.white70,
                          fontSize: 11,
                          fontFamily: 'monospace',
                          fontWeight: _isOfflineMode ? FontWeight.bold : FontWeight.normal,
                        ),
                      ),
                    ],
                  ),
                  Text(
                    _isOfflineMode ? 'Zero-Internet' : '43 Classes',
                    style: TextStyle(
                      color: _isOfflineMode ? Colors.orangeAccent : const Color(0xFF0C8EE9),
                      fontSize: 11,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ],
              ),
            ),

            // Viewfinder / Image Container
            Container(
              height: 250,
              decoration: BoxDecoration(
                color: const Color(0xFF131B2E),
                borderRadius: BorderRadius.circular(20),
                border: Border.all(color: const Color(0xFF1E293B)),
              ),
              child: ClipRRect(
                borderRadius: BorderRadius.circular(20),
                child: _imageBytes != null
                    ? Image.memory(_imageBytes!, fit: BoxFit.contain)
                    : Center(
                        child: Column(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            Icon(Icons.add_a_photo_outlined, size: 48, color: Colors.white24),
                            const SizedBox(height: 12),
                            const Text(
                              'Capture a traffic sign image with camera\nor pick from device gallery',
                              style: TextStyle(color: Colors.white54, fontSize: 12),
                              textAlign: TextAlign.center,
                            ),
                          ],
                        ),
                      ),
              ),
            ),
            const SizedBox(height: 16),

            // Capture & Gallery Action Buttons
            Row(
              children: [
                Expanded(
                  child: ElevatedButton.icon(
                    onPressed: _loading ? null : () => _pickImage(ImageSource.camera),
                    icon: const Icon(Icons.camera_alt, size: 18),
                    label: const Text('Capture Camera', style: TextStyle(fontSize: 13, fontWeight: FontWeight.bold)),
                    style: ElevatedButton.styleFrom(
                      backgroundColor: const Color(0xFF0C8EE9),
                      foregroundColor: Colors.white,
                      padding: const EdgeInsets.symmetric(vertical: 14),
                      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                    ),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: OutlinedButton.icon(
                    onPressed: _loading ? null : () => _pickImage(ImageSource.gallery),
                    icon: const Icon(Icons.photo_library, size: 18, color: Colors.white),
                    label: const Text('Select Gallery', style: TextStyle(fontSize: 13, color: Colors.white)),
                    style: OutlinedButton.styleFrom(
                      side: const BorderSide(color: Color(0xFF1E293B)),
                      backgroundColor: const Color(0xFF131B2E),
                      padding: const EdgeInsets.symmetric(vertical: 14),
                      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 16),

            if (_loading) ...[
              const Center(
                child: Padding(
                  padding: EdgeInsets.all(24.0),
                  child: Column(
                    children: [
                      CircularProgressIndicator(color: Color(0xFF0C8EE9)),
                      SizedBox(height: 12),
                      Text('Running dual-branch GTSRB CNN inference & AI restoration...', style: TextStyle(fontSize: 12, color: Colors.white60)),
                    ],
                  ),
                ),
              ),
            ],

            if (_error != null) ...[
              Container(
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: Colors.red.withValues(alpha: 0.15),
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(color: Colors.redAccent.withValues(alpha: 0.5)),
                ),
                child: Row(
                  children: [
                    const Icon(Icons.error_outline, color: Colors.redAccent, size: 20),
                    const SizedBox(width: 8),
                    Expanded(child: Text(_error!, style: const TextStyle(color: Colors.redAccent, fontSize: 12))),
                  ],
                ),
              ),
              const SizedBox(height: 16),
            ],

            // Inference Results
            if (_predictionResult != null) ...[
              // Not-a-traffic-sign rejection banner
              if (_predictionResult!['status'] == 'NOT_A_TRAFFIC_SIGN' ||
                  _predictionResult!['is_traffic_sign'] == false)
                _buildNotASignBanner(),
              // Uncertain / blurry sign banner (shown alongside result)
              if (_predictionResult!['status'] == 'UNCERTAIN_SIGN')
                _buildUncertainBanner(_predictionResult!['readability_warning'] ??
                    'Traffic sign detected, but image is blurry, unclear or partially visible.'),
              // Normal result card (only when it IS a valid traffic sign)
              if (_predictionResult!['status'] != 'NOT_A_TRAFFIC_SIGN' &&
                  _predictionResult!['is_traffic_sign'] != false)
                _buildTwoBranchInferenceCard(_predictionResult!),
              // Multi-sign indicator
              if ((_predictionResult!['signs_detected_count'] ?? 1) > 1)
                _buildMultiSignBadge(_predictionResult!['signs_detected_count'] as int),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildTwoBranchInferenceCard(Map<String, dynamic> data) {
    final orig = data['original_prediction'];
    final quality = data['image_quality'];
    final enhanced = data['enhanced_prediction'];
    final comp = data['prediction_comparison'];
    final warning = data['readability_warning'];
    final enhB64 = data['enhanced_image_base64'];

    final isInsufficient = warning == 'Image quality insufficient for reliable recognition.' ||
        (quality['readability_score'] as num) < 25 ||
        quality['insufficient_for_recognition'] == true;

    final isLowConf = (orig['confidence'] as num) < 0.60 ||
        (enhanced != null && (enhanced['confidence'] as num) < 0.60);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        // 0. Offline Mode Badge
        if (data['is_offline'] == true)
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
            margin: const EdgeInsets.only(bottom: 12),
            decoration: BoxDecoration(
              color: Colors.orange.withValues(alpha: 0.15),
              borderRadius: BorderRadius.circular(10),
              border: Border.all(color: Colors.orangeAccent.withValues(alpha: 0.5)),
            ),
            child: const Row(
              children: [
                Icon(Icons.offline_pin, color: Colors.orangeAccent, size: 18),
                SizedBox(width: 8),
                Expanded(
                  child: Text(
                    'PROCESSED OFFLINE ON-DEVICE (ONNX RT) • Zero-Cloud Dependency',
                    style: TextStyle(
                      color: Colors.orangeAccent,
                      fontSize: 11,
                      fontWeight: FontWeight.bold,
                      letterSpacing: 0.5,
                    ),
                  ),
                ),
              ],
            ),
          ),
        // 1. Critical Quality Warning Banner
        if (isInsufficient)
          Container(
            padding: const EdgeInsets.all(12),
            margin: const EdgeInsets.only(bottom: 12),
            decoration: BoxDecoration(
              color: Colors.red.withValues(alpha: 0.25),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: Colors.redAccent),
            ),
            child: const Row(
              children: [
                Icon(Icons.dangerous_rounded, color: Colors.redAccent, size: 22),
                SizedBox(width: 8),
                Expanded(
                  child: Text(
                    'Image quality insufficient for reliable recognition.',
                    style: TextStyle(color: Colors.redAccent, fontSize: 11, fontWeight: FontWeight.bold),
                  ),
                ),
              ],
            ),
          )
        else if (isLowConf)
          Container(
            padding: const EdgeInsets.all(12),
            margin: const EdgeInsets.only(bottom: 12),
            decoration: BoxDecoration(
              color: Colors.amber.withValues(alpha: 0.2),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: Colors.amberAccent.withValues(alpha: 0.5)),
            ),
            child: const Row(
              children: [
                Icon(Icons.warning_amber_rounded, color: Colors.amberAccent, size: 20),
                SizedBox(width: 8),
                Expanded(
                  child: Text(
                    'Uncertainty Warning: Model confidence is below 60%. The sign image may be degraded or ambiguous.',
                    style: TextStyle(color: Colors.amberAccent, fontSize: 11),
                  ),
                ),
              ],
            ),
          ),

        // 2. Dual-Branch Comparison Summary Banner
        if (comp != null && enhanced != null)
          Container(
            padding: const EdgeInsets.all(12),
            margin: const EdgeInsets.only(bottom: 14),
            decoration: BoxDecoration(
              color: comp['status'] == 'improved'
                  ? Colors.green.withValues(alpha: 0.15)
                  : comp['status'] == 'reduced'
                  ? Colors.amber.withValues(alpha: 0.15)
                  : const Color(0xFF131B2E),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(
                color: comp['status'] == 'improved'
                    ? Colors.greenAccent.withValues(alpha: 0.4)
                    : comp['status'] == 'reduced'
                    ? Colors.amberAccent.withValues(alpha: 0.4)
                    : const Color(0xFF1E293B),
              ),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Row(
                      children: [
                        Icon(
                          comp['status'] == 'improved' ? Icons.trending_up : Icons.trending_down,
                          color: comp['status'] == 'improved' ? Colors.greenAccent : Colors.amberAccent,
                          size: 18,
                        ),
                        const SizedBox(width: 6),
                        Text(
                          comp['same_class_predicted'] ? 'PREDICTIONS AGREE' : 'CLASS SHIFT DETECTED',
                          style: TextStyle(
                            fontSize: 11,
                            fontWeight: FontWeight.bold,
                            color: comp['same_class_predicted'] ? Colors.greenAccent : Colors.amberAccent,
                            letterSpacing: 0.8,
                          ),
                        ),
                      ],
                    ),
                    Text(
                      'Δc: ${(comp['confidence_delta_percentage'] as num) >= 0 ? '+' : ''}${(comp['confidence_delta_percentage'] as num).toStringAsFixed(1)}%',
                      style: TextStyle(
                        fontSize: 12,
                        fontWeight: FontWeight.bold,
                        fontFamily: 'monospace',
                        color: comp['status'] == 'improved' ? Colors.greenAccent : Colors.amberAccent,
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 6),
                Text(
                  comp['summary'] ?? '',
                  style: const TextStyle(fontSize: 11, color: Colors.white70),
                ),
              ],
            ),
          ),

        // 3. BRANCH 1: ORIGINAL IMAGE BRANCH
        Container(
          padding: const EdgeInsets.all(14),
          margin: const EdgeInsets.only(bottom: 12),
          decoration: BoxDecoration(
            color: const Color(0xFF131B2E),
            borderRadius: BorderRadius.circular(16),
            border: Border.all(color: const Color(0xFF1E293B)),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  const Text('BRANCH 1: ORIGINAL IMAGE (RAW)', style: TextStyle(fontSize: 10, fontWeight: FontWeight.bold, color: Colors.white54, letterSpacing: 0.8)),
                  Container(
                    padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                    decoration: BoxDecoration(
                      color: Colors.green.withValues(alpha: 0.2),
                      borderRadius: BorderRadius.circular(6),
                      border: Border.all(color: Colors.greenAccent.withValues(alpha: 0.4)),
                    ),
                    child: Text(
                      '${((orig['confidence'] as num) * 100).toStringAsFixed(1)}% Conf',
                      style: const TextStyle(fontSize: 11, fontWeight: FontWeight.bold, color: Colors.greenAccent, fontFamily: 'monospace'),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              Text(
                orig['class_name'],
                style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold, color: Colors.white),
              ),
              Text(
                'Class #${orig['class_id']} • ${orig['category'] ?? 'General'}',
                style: const TextStyle(fontSize: 11, color: Colors.white60),
              ),
              const SizedBox(height: 10),

              // Top 5 Candidates
              const Text('Top-5 Softmax Distribution (Original):', style: TextStyle(fontSize: 10, color: Colors.white38)),
              const SizedBox(height: 4),
              ...(orig['top5'] as List).take(5).map((item) {
                final pct = (item['percentage'] as num).toDouble();
                return Padding(
                  padding: const EdgeInsets.symmetric(vertical: 2.0),
                  child: Row(
                    children: [
                      Expanded(
                        flex: 3,
                        child: Text(item['class_name'], style: const TextStyle(color: Colors.white70, fontSize: 11), overflow: TextOverflow.ellipsis),
                      ),
                      Expanded(
                        flex: 2,
                        child: LinearProgressIndicator(
                          value: pct / 100,
                          backgroundColor: const Color(0xFF090D16),
                          valueColor: const AlwaysStoppedAnimation<Color>(Colors.white38),
                          minHeight: 4,
                        ),
                      ),
                      const SizedBox(width: 8),
                      Text('${pct.toStringAsFixed(0)}%', style: const TextStyle(color: Colors.white54, fontSize: 10, fontFamily: 'monospace')),
                    ],
                  ),
                );
              }),
            ],
          ),
        ),

        // 4. BRANCH 2: AI-ENHANCED IMAGE BRANCH
        if (enhanced != null)
          Container(
            padding: const EdgeInsets.all(14),
            margin: const EdgeInsets.only(bottom: 12),
            decoration: BoxDecoration(
              color: const Color(0xFF131B2E),
              borderRadius: BorderRadius.circular(16),
              border: Border.all(color: const Color(0xFF0C8EE9).withValues(alpha: 0.5)),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    const Row(
                      children: [
                        Icon(Icons.auto_awesome, size: 14, color: Color(0xFF38BDF8)),
                        SizedBox(width: 4),
                        Text('BRANCH 2: AI-ENHANCED IMAGE', style: TextStyle(fontSize: 10, fontWeight: FontWeight.bold, color: Color(0xFF38BDF8), letterSpacing: 0.8)),
                      ],
                    ),
                    Container(
                      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                      decoration: BoxDecoration(
                        color: const Color(0xFF0C8EE9).withValues(alpha: 0.25),
                        borderRadius: BorderRadius.circular(6),
                        border: Border.all(color: const Color(0xFF38BDF8).withValues(alpha: 0.5)),
                      ),
                      child: Text(
                        '${((enhanced['confidence'] as num) * 100).toStringAsFixed(1)}% Conf',
                        style: const TextStyle(fontSize: 11, fontWeight: FontWeight.bold, color: Color(0xFF38BDF8), fontFamily: 'monospace'),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 8),
                Text(
                  enhanced['class_name'],
                  style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold, color: Colors.white),
                ),
                Text(
                  'Class #${enhanced['class_id']} • ${enhanced['category'] ?? 'General'}',
                  style: const TextStyle(fontSize: 11, color: Color(0xFF38BDF8)),
                ),
                if (enhB64 != null) ...[
                  const SizedBox(height: 8),
                  Container(
                    height: 100,
                    width: double.infinity,
                    decoration: BoxDecoration(
                      color: const Color(0xFF090D16),
                      borderRadius: BorderRadius.circular(8),
                      border: Border.all(color: const Color(0xFF0C8EE9).withValues(alpha: 0.3)),
                    ),
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(8),
                      child: Image.memory(base64Decode(enhB64), fit: BoxFit.contain),
                    ),
                  ),
                ],
                const SizedBox(height: 10),

                // Top 5 Candidates (Enhanced)
                const Text('Top-5 Softmax Distribution (Enhanced):', style: TextStyle(fontSize: 10, color: Colors.white38)),
                const SizedBox(height: 4),
                ...(enhanced['top5'] as List).take(5).map((item) {
                  final pct = (item['percentage'] as num).toDouble();
                  return Padding(
                    padding: const EdgeInsets.symmetric(vertical: 2.0),
                    child: Row(
                      children: [
                        Expanded(
                          flex: 3,
                          child: Text(item['class_name'], style: const TextStyle(color: Colors.white70, fontSize: 11), overflow: TextOverflow.ellipsis),
                        ),
                        Expanded(
                          flex: 2,
                          child: LinearProgressIndicator(
                            value: pct / 100,
                            backgroundColor: const Color(0xFF090D16),
                            valueColor: const AlwaysStoppedAnimation<Color>(Color(0xFF0C8EE9)),
                            minHeight: 4,
                          ),
                        ),
                        const SizedBox(width: 8),
                        Text('${pct.toStringAsFixed(0)}%', style: const TextStyle(color: Colors.white54, fontSize: 10, fontFamily: 'monospace')),
                      ],
                    ),
                  );
                }),
              ],
            ),
          ),

        // Navigation button to full 4-view inspection
        OutlinedButton.icon(
          onPressed: () {
            Navigator.pushNamed(context, '/enhancement');
          },
          icon: const Icon(Icons.fullscreen, size: 16, color: Color(0xFF38BDF8)),
          label: const Text('Inspect 4-View Metrics & Applied Pipeline Steps', style: TextStyle(fontSize: 12, color: Color(0xFF38BDF8))),
          style: OutlinedButton.styleFrom(
            side: const BorderSide(color: Color(0xFF0C8EE9)),
            padding: const EdgeInsets.symmetric(vertical: 12),
            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
          ),
        ),
      ],
    );
  }

  /// Red banner shown when image is NOT a traffic sign at all
  Widget _buildNotASignBanner() {
    return Container(
      margin: const EdgeInsets.only(bottom: 16),
      padding: const EdgeInsets.all(20),
      decoration: BoxDecoration(
        color: Colors.red.shade900.withValues(alpha: 0.25),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: Colors.redAccent.withValues(alpha: 0.7), width: 1.5),
      ),
      child: Row(
        children: [
          const Icon(Icons.cancel_outlined, color: Colors.redAccent, size: 32),
          const SizedBox(width: 14),
          const Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  "It's not a traffic sign.",
                  style: TextStyle(
                    color: Colors.redAccent,
                    fontSize: 17,
                    fontWeight: FontWeight.bold,
                  ),
                ),
                SizedBox(height: 4),
                Text(
                  'No traffic sign was detected in this image. Please upload an image containing a valid traffic sign.',
                  style: TextStyle(color: Colors.red, fontSize: 12),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  /// Amber banner shown when a sign is detected but image is blurry/unclear
  Widget _buildUncertainBanner(String message) {
    return Container(
      margin: const EdgeInsets.only(bottom: 12),
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
      decoration: BoxDecoration(
        color: Colors.amber.shade900.withValues(alpha: 0.2),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: Colors.amber.withValues(alpha: 0.6)),
      ),
      child: Row(
        children: [
          const Icon(Icons.warning_amber_rounded, color: Colors.amber, size: 20),
          const SizedBox(width: 10),
          Expanded(
            child: Text(message, style: const TextStyle(color: Colors.amber, fontSize: 12)),
          ),
        ],
      ),
    );
  }

  /// Blue info badge when multiple signs are detected in one image
  Widget _buildMultiSignBadge(int count) {
    return Container(
      margin: const EdgeInsets.only(top: 10),
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
      decoration: BoxDecoration(
        color: const Color(0xFF0C8EE9).withValues(alpha: 0.15),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: const Color(0xFF0C8EE9).withValues(alpha: 0.5)),
      ),
      child: Row(
        children: [
          const Icon(Icons.layers_outlined, color: Color(0xFF38BDF8), size: 20),
          const SizedBox(width: 10),
          Expanded(
            child: Text(
              '$count traffic signs detected in this image. Showing primary (highest confidence) result above.',
              style: const TextStyle(color: Color(0xFF38BDF8), fontSize: 12),
            ),
          ),
        ],
      ),
    );
  }
}
