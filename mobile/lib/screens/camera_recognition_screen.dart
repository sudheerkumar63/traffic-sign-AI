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

class _CameraRecognitionScreenState extends State<CameraRecognitionScreen>
    with TickerProviderStateMixin {
  final ImagePicker _picker = ImagePicker();
  Uint8List? _imageBytes;
  String? _imageName;
  bool _enhance = true;
  bool _loading = false;
  bool _isOfflineMode = false;
  String? _error;
  Map<String, dynamic>? _predictionResult;

  // Animation controller for loading dots
  late AnimationController _dotsController;
  late Animation<int> _dotsAnimation;

  @override
  void initState() {
    super.initState();
    _dotsController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1200),
    )..repeat();
    _dotsAnimation = IntTween(begin: 0, end: 3).animate(_dotsController);
  }

  @override
  void dispose() {
    _dotsController.dispose();
    super.dispose();
  }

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
      backgroundColor: const Color(0xFF070B14),
      appBar: AppBar(
        backgroundColor: const Color(0xFF0A101D),
        elevation: 0,
        bottom: PreferredSize(
          preferredSize: const Size.fromHeight(1),
          child: Container(height: 1, color: const Color(0xFF1A263D)),
        ),
        leading: Padding(
          padding: const EdgeInsets.all(10.0),
          child: Container(
            decoration: BoxDecoration(
              gradient: const LinearGradient(
                colors: [Color(0xFF007DFE), Color(0xFF00E5FF)],
                begin: Alignment.topLeft,
                end: Alignment.bottomRight,
              ),
              borderRadius: BorderRadius.circular(8),
            ),
            child: const Icon(Icons.traffic, color: Colors.white, size: 20),
          ),
        ),
        title: const Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              'Sign Recognition',
              style: TextStyle(
                fontSize: 15,
                color: Colors.white,
                fontWeight: FontWeight.bold,
              ),
            ),
            Text(
              'GTSRB NEURAL CLASSIFIER',
              style: TextStyle(
                fontSize: 10,
                letterSpacing: 1.2,
                color: Color(0xFF64748B),
                fontFamily: 'monospace',
              ),
            ),
          ],
        ),
        actions: [
          IconButton(
            tooltip: _isOfflineMode ? 'Switch to Cloud Online' : 'Switch to On-Device Offline',
            icon: Icon(
              _isOfflineMode ? Icons.wifi_off : Icons.cloud_done,
              color: _isOfflineMode ? const Color(0xFFF59E0B) : const Color(0xFF10B981),
            ),
            onPressed: () {
              setState(() => _isOfflineMode = !_isOfflineMode);
              if (_imageBytes != null) _runInference();
            },
          ),
          Padding(
            padding: const EdgeInsets.only(right: 8.0),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Text(
                  'Enh',
                  style: TextStyle(fontSize: 11, color: Color(0xFF94A3B8)),
                ),
                Switch(
                  value: _enhance,
                  onChanged: (val) {
                    setState(() => _enhance = val);
                    if (_imageBytes != null) _runInference();
                  },
                  activeTrackColor: const Color(0xFF007DFE),
                  activeThumbColor: Colors.white,
                ),
              ],
            ),
          ),
        ],
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Mode Status Bar
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
              margin: const EdgeInsets.only(bottom: 12),
              decoration: BoxDecoration(
                gradient: _isOfflineMode
                    ? LinearGradient(
                        colors: [
                          const Color(0xFFF59E0B).withValues(alpha: 0.15),
                          const Color(0xFF0E1626),
                        ],
                        begin: Alignment.centerLeft,
                        end: Alignment.centerRight,
                      )
                    : null,
                color: _isOfflineMode ? null : const Color(0xFF0E1626),
                borderRadius: BorderRadius.circular(10),
                border: Border.all(
                  color: _isOfflineMode
                      ? const Color(0xFFF59E0B).withValues(alpha: 0.5)
                      : const Color(0xFF1A263D),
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
                        color: _isOfflineMode
                            ? const Color(0xFFF59E0B)
                            : const Color(0xFF10B981),
                      ),
                      const SizedBox(width: 6),
                      Text(
                        _isOfflineMode
                            ? 'Mode: On-Device ONNX (Offline)'
                            : 'Mode: Cloud PyTorch API (98.38% Acc)',
                        style: TextStyle(
                          color: _isOfflineMode
                              ? const Color(0xFFF59E0B)
                              : const Color(0xFF94A3B8),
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
                      color: _isOfflineMode
                          ? const Color(0xFFF59E0B)
                          : const Color(0xFF007DFE),
                      fontSize: 11,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ],
              ),
            ),

            // Viewfinder / Image Container
            Container(
              height: 270,
              decoration: BoxDecoration(
                color: const Color(0xFF0E1626),
                borderRadius: BorderRadius.circular(20),
                border: Border.all(color: const Color(0xFF1A263D)),
              ),
              child: ClipRRect(
                borderRadius: BorderRadius.circular(20),
                child: _imageBytes != null
                    ? Image.memory(_imageBytes!, fit: BoxFit.contain)
                    : Stack(
                        children: [
                          // Placeholder text
                          Center(
                            child: Column(
                              mainAxisAlignment: MainAxisAlignment.center,
                              children: [
                                Icon(
                                  Icons.add_a_photo_outlined,
                                  size: 48,
                                  color: const Color(0xFF1A263D),
                                ),
                                const SizedBox(height: 12),
                                const Text(
                                  'Capture a traffic sign image with camera\nor pick from device gallery',
                                  style: TextStyle(color: Color(0xFF64748B), fontSize: 12),
                                  textAlign: TextAlign.center,
                                ),
                              ],
                            ),
                          ),
                          // Corner reticle overlay
                          Positioned.fill(
                            child: CustomPaint(
                              painter: _CornerReticlePainter(
                                color: const Color(0xFF007DFE),
                                strokeWidth: 2.5,
                                cornerLength: 20,
                                padding: 16,
                              ),
                            ),
                          ),
                        ],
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
                    label: const Text(
                      'Capture Camera',
                      style: TextStyle(fontSize: 13, fontWeight: FontWeight.bold),
                    ),
                    style: ElevatedButton.styleFrom(
                      backgroundColor: const Color(0xFF007DFE),
                      foregroundColor: Colors.white,
                      padding: const EdgeInsets.symmetric(vertical: 14),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: OutlinedButton.icon(
                    onPressed: _loading ? null : () => _pickImage(ImageSource.gallery),
                    icon: const Icon(Icons.photo_library, size: 18, color: Colors.white),
                    label: const Text(
                      'Select Gallery',
                      style: TextStyle(fontSize: 13, color: Colors.white),
                    ),
                    style: OutlinedButton.styleFrom(
                      side: const BorderSide(color: Color(0xFF1A263D)),
                      backgroundColor: const Color(0xFF0E1626),
                      padding: const EdgeInsets.symmetric(vertical: 14),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 16),

            // Loading indicator with animated dots
            if (_loading) ...[
              Container(
                padding: const EdgeInsets.symmetric(vertical: 28, horizontal: 20),
                decoration: BoxDecoration(
                  color: const Color(0xFF0E1626),
                  borderRadius: BorderRadius.circular(16),
                  border: Border.all(color: const Color(0xFF1A263D)),
                ),
                child: Column(
                  children: [
                    const SizedBox(
                      width: 32,
                      height: 32,
                      child: CircularProgressIndicator(
                        color: Color(0xFF007DFE),
                        strokeWidth: 2.5,
                      ),
                    ),
                    const SizedBox(height: 14),
                    AnimatedBuilder(
                      animation: _dotsAnimation,
                      builder: (context, _) {
                        final dots = '.' * (_dotsAnimation.value + 1);
                        return Text(
                          'Analysing$dots',
                          style: const TextStyle(
                            fontSize: 13,
                            color: Color(0xFF38BDF8),
                            fontFamily: 'monospace',
                            fontWeight: FontWeight.w600,
                            letterSpacing: 0.5,
                          ),
                        );
                      },
                    ),
                    const SizedBox(height: 4),
                    const Text(
                      'Running dual-branch GTSRB CNN inference & AI restoration...',
                      style: TextStyle(fontSize: 11, color: Color(0xFF64748B)),
                      textAlign: TextAlign.center,
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 16),
            ],

            // Error container with left accent border
            if (_error != null) ...[
              Container(
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: Colors.red.withValues(alpha: 0.1),
                  borderRadius: BorderRadius.circular(12),
                  border: Border(
                    left: const BorderSide(color: Colors.redAccent, width: 3),
                    top: BorderSide(color: Colors.redAccent.withValues(alpha: 0.3)),
                    right: BorderSide(color: Colors.redAccent.withValues(alpha: 0.3)),
                    bottom: BorderSide(color: Colors.redAccent.withValues(alpha: 0.3)),
                  ),
                ),
                child: Row(
                  children: [
                    const Icon(Icons.error_outline, color: Colors.redAccent, size: 20),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        _error!,
                        style: const TextStyle(color: Colors.redAccent, fontSize: 12),
                      ),
                    ),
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
        // Section label
        Padding(
          padding: const EdgeInsets.only(bottom: 10),
          child: Row(
            children: [
              Container(
                width: 3,
                height: 16,
                decoration: BoxDecoration(
                  gradient: const LinearGradient(
                    colors: [Color(0xFF007DFE), Color(0xFF00E5FF)],
                    begin: Alignment.topCenter,
                    end: Alignment.bottomCenter,
                  ),
                  borderRadius: BorderRadius.circular(2),
                ),
              ),
              const SizedBox(width: 8),
              const Text(
                'INFERENCE RESULTS',
                style: TextStyle(
                  fontSize: 10,
                  fontWeight: FontWeight.bold,
                  color: Color(0xFF94A3B8),
                  letterSpacing: 1.4,
                  fontFamily: 'monospace',
                ),
              ),
            ],
          ),
        ),

        // 0. Offline Mode Badge
        if (data['is_offline'] == true)
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
            margin: const EdgeInsets.only(bottom: 12),
            decoration: BoxDecoration(
              color: const Color(0xFFF59E0B).withValues(alpha: 0.12),
              borderRadius: BorderRadius.circular(10),
              border: Border(
                left: const BorderSide(color: Color(0xFFF59E0B), width: 3),
                top: BorderSide(color: const Color(0xFFF59E0B).withValues(alpha: 0.3)),
                right: BorderSide(color: const Color(0xFFF59E0B).withValues(alpha: 0.3)),
                bottom: BorderSide(color: const Color(0xFFF59E0B).withValues(alpha: 0.3)),
              ),
            ),
            child: const Row(
              children: [
                Icon(Icons.offline_pin, color: Color(0xFFF59E0B), size: 18),
                SizedBox(width: 8),
                Expanded(
                  child: Text(
                    'PROCESSED OFFLINE ON-DEVICE (ONNX RT) • Zero-Cloud Dependency',
                    style: TextStyle(
                      color: Color(0xFFF59E0B),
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
              color: Colors.red.withValues(alpha: 0.15),
              borderRadius: BorderRadius.circular(12),
              border: Border(
                left: const BorderSide(color: Colors.redAccent, width: 3),
                top: BorderSide(color: Colors.redAccent.withValues(alpha: 0.4)),
                right: BorderSide(color: Colors.redAccent.withValues(alpha: 0.4)),
                bottom: BorderSide(color: Colors.redAccent.withValues(alpha: 0.4)),
              ),
            ),
            child: const Row(
              children: [
                Icon(Icons.dangerous_rounded, color: Colors.redAccent, size: 22),
                SizedBox(width: 8),
                Expanded(
                  child: Text(
                    'Image quality insufficient for reliable recognition.',
                    style: TextStyle(
                      color: Colors.redAccent,
                      fontSize: 11,
                      fontWeight: FontWeight.bold,
                    ),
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
              color: const Color(0xFFF59E0B).withValues(alpha: 0.1),
              borderRadius: BorderRadius.circular(12),
              border: Border(
                left: const BorderSide(color: Color(0xFFF59E0B), width: 3),
                top: BorderSide(color: const Color(0xFFF59E0B).withValues(alpha: 0.3)),
                right: BorderSide(color: const Color(0xFFF59E0B).withValues(alpha: 0.3)),
                bottom: BorderSide(color: const Color(0xFFF59E0B).withValues(alpha: 0.3)),
              ),
            ),
            child: const Row(
              children: [
                Icon(Icons.warning_amber_rounded, color: Color(0xFFF59E0B), size: 20),
                SizedBox(width: 8),
                Expanded(
                  child: Text(
                    'Uncertainty Warning: Model confidence is below 60%. The sign image may be degraded or ambiguous.',
                    style: TextStyle(color: Color(0xFFF59E0B), fontSize: 11),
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
                  ? const Color(0xFF10B981).withValues(alpha: 0.1)
                  : comp['status'] == 'reduced'
                  ? const Color(0xFFF59E0B).withValues(alpha: 0.1)
                  : const Color(0xFF0E1626),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(
                color: comp['status'] == 'improved'
                    ? const Color(0xFF10B981).withValues(alpha: 0.4)
                    : comp['status'] == 'reduced'
                    ? const Color(0xFFF59E0B).withValues(alpha: 0.4)
                    : const Color(0xFF1A263D),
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
                          comp['status'] == 'improved'
                              ? Icons.trending_up
                              : Icons.trending_down,
                          color: comp['status'] == 'improved'
                              ? const Color(0xFF10B981)
                              : const Color(0xFFF59E0B),
                          size: 18,
                        ),
                        const SizedBox(width: 6),
                        Text(
                          comp['same_class_predicted']
                              ? 'PREDICTIONS AGREE'
                              : 'CLASS SHIFT DETECTED',
                          style: TextStyle(
                            fontSize: 11,
                            fontWeight: FontWeight.bold,
                            color: comp['same_class_predicted']
                                ? const Color(0xFF10B981)
                                : const Color(0xFFF59E0B),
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
                        color: comp['status'] == 'improved'
                            ? const Color(0xFF10B981)
                            : const Color(0xFFF59E0B),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 6),
                Text(
                  comp['summary'] ?? '',
                  style: const TextStyle(fontSize: 11, color: Color(0xFF94A3B8)),
                ),
              ],
            ),
          ),

        // 3. BRANCH 1: ORIGINAL IMAGE BRANCH
        Container(
          padding: const EdgeInsets.all(14),
          margin: const EdgeInsets.only(bottom: 12),
          decoration: BoxDecoration(
            color: const Color(0xFF0E1626),
            borderRadius: BorderRadius.circular(16),
            border: Border(
              left: const BorderSide(color: Color(0xFF10B981), width: 3),
              top: const BorderSide(color: Color(0xFF1A263D)),
              right: const BorderSide(color: Color(0xFF1A263D)),
              bottom: const BorderSide(color: Color(0xFF1A263D)),
            ),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  const Text(
                    'BRANCH 1: ORIGINAL IMAGE (RAW)',
                    style: TextStyle(
                      fontSize: 10,
                      fontWeight: FontWeight.bold,
                      color: Color(0xFF94A3B8),
                      letterSpacing: 0.8,
                    ),
                  ),
                  Container(
                    padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                    decoration: BoxDecoration(
                      color: const Color(0xFF10B981).withValues(alpha: 0.15),
                      borderRadius: BorderRadius.circular(6),
                      border: Border.all(
                        color: const Color(0xFF10B981).withValues(alpha: 0.5),
                      ),
                    ),
                    child: Text(
                      '${((orig['confidence'] as num) * 100).toStringAsFixed(1)}% Conf',
                      style: const TextStyle(
                        fontSize: 11,
                        fontWeight: FontWeight.bold,
                        color: Color(0xFF10B981),
                        fontFamily: 'monospace',
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              Text(
                orig['class_name'],
                style: const TextStyle(
                  fontSize: 16,
                  fontWeight: FontWeight.bold,
                  color: Colors.white,
                ),
              ),
              Text(
                'Class #${orig['class_id']} • ${orig['category'] ?? 'General'}',
                style: const TextStyle(fontSize: 11, color: Color(0xFF64748B)),
              ),
              const SizedBox(height: 10),

              // Top 5 Candidates
              const Text(
                'Top-5 Softmax Distribution (Original):',
                style: TextStyle(fontSize: 10, color: Color(0xFF64748B)),
              ),
              const SizedBox(height: 4),
              ...(orig['top5'] as List).take(5).map((item) {
                final pct = (item['percentage'] as num).toDouble();
                return Padding(
                  padding: const EdgeInsets.symmetric(vertical: 2.0),
                  child: Row(
                    children: [
                      Expanded(
                        flex: 3,
                        child: Text(
                          item['class_name'],
                          style: const TextStyle(color: Color(0xFF94A3B8), fontSize: 11),
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      Expanded(
                        flex: 2,
                        child: LinearProgressIndicator(
                          value: pct / 100,
                          backgroundColor: const Color(0xFF070B14),
                          valueColor: const AlwaysStoppedAnimation<Color>(Color(0xFF10B981)),
                          minHeight: 4,
                        ),
                      ),
                      const SizedBox(width: 8),
                      Text(
                        '${pct.toStringAsFixed(0)}%',
                        style: const TextStyle(
                          color: Color(0xFF64748B),
                          fontSize: 10,
                          fontFamily: 'monospace',
                        ),
                      ),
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
              color: const Color(0xFF0E1626),
              borderRadius: BorderRadius.circular(16),
              border: Border(
                left: const BorderSide(color: Color(0xFF007DFE), width: 3),
                top: BorderSide(color: const Color(0xFF007DFE).withValues(alpha: 0.3)),
                right: BorderSide(color: const Color(0xFF007DFE).withValues(alpha: 0.3)),
                bottom: BorderSide(color: const Color(0xFF007DFE).withValues(alpha: 0.3)),
              ),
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
                        Text(
                          'BRANCH 2: AI-ENHANCED IMAGE',
                          style: TextStyle(
                            fontSize: 10,
                            fontWeight: FontWeight.bold,
                            color: Color(0xFF38BDF8),
                            letterSpacing: 0.8,
                          ),
                        ),
                      ],
                    ),
                    Container(
                      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                      decoration: BoxDecoration(
                        color: const Color(0xFF007DFE).withValues(alpha: 0.15),
                        borderRadius: BorderRadius.circular(6),
                        border: Border.all(
                          color: const Color(0xFF38BDF8).withValues(alpha: 0.5),
                        ),
                      ),
                      child: Text(
                        '${((enhanced['confidence'] as num) * 100).toStringAsFixed(1)}% Conf',
                        style: const TextStyle(
                          fontSize: 11,
                          fontWeight: FontWeight.bold,
                          color: Color(0xFF38BDF8),
                          fontFamily: 'monospace',
                        ),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 8),
                Text(
                  enhanced['class_name'],
                  style: const TextStyle(
                    fontSize: 16,
                    fontWeight: FontWeight.bold,
                    color: Colors.white,
                  ),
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
                      color: const Color(0xFF070B14),
                      borderRadius: BorderRadius.circular(8),
                      border: Border.all(
                        color: const Color(0xFF007DFE).withValues(alpha: 0.3),
                      ),
                    ),
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(8),
                      child: Image.memory(base64Decode(enhB64), fit: BoxFit.contain),
                    ),
                  ),
                ],
                const SizedBox(height: 10),

                // Top 5 Candidates (Enhanced)
                const Text(
                  'Top-5 Softmax Distribution (Enhanced):',
                  style: TextStyle(fontSize: 10, color: Color(0xFF64748B)),
                ),
                const SizedBox(height: 4),
                ...(enhanced['top5'] as List).take(5).map((item) {
                  final pct = (item['percentage'] as num).toDouble();
                  return Padding(
                    padding: const EdgeInsets.symmetric(vertical: 2.0),
                    child: Row(
                      children: [
                        Expanded(
                          flex: 3,
                          child: Text(
                            item['class_name'],
                            style: const TextStyle(color: Color(0xFF94A3B8), fontSize: 11),
                            overflow: TextOverflow.ellipsis,
                          ),
                        ),
                        Expanded(
                          flex: 2,
                          child: LinearProgressIndicator(
                            value: pct / 100,
                            backgroundColor: const Color(0xFF070B14),
                            valueColor: const AlwaysStoppedAnimation<Color>(Color(0xFF007DFE)),
                            minHeight: 4,
                          ),
                        ),
                        const SizedBox(width: 8),
                        Text(
                          '${pct.toStringAsFixed(0)}%',
                          style: const TextStyle(
                            color: Color(0xFF64748B),
                            fontSize: 10,
                            fontFamily: 'monospace',
                          ),
                        ),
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
          label: const Text(
            'Inspect 4-View Metrics & Applied Pipeline Steps',
            style: TextStyle(fontSize: 12, color: Color(0xFF38BDF8)),
          ),
          style: OutlinedButton.styleFrom(
            side: const BorderSide(color: Color(0xFF007DFE)),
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
        color: Colors.red.shade900.withValues(alpha: 0.2),
        borderRadius: BorderRadius.circular(14),
        border: Border(
          left: const BorderSide(color: Colors.redAccent, width: 3),
          top: BorderSide(color: Colors.redAccent.withValues(alpha: 0.5)),
          right: BorderSide(color: Colors.redAccent.withValues(alpha: 0.5)),
          bottom: BorderSide(color: Colors.redAccent.withValues(alpha: 0.5)),
        ),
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
        color: const Color(0xFFF59E0B).withValues(alpha: 0.1),
        borderRadius: BorderRadius.circular(10),
        border: Border(
          left: const BorderSide(color: Color(0xFFF59E0B), width: 3),
          top: BorderSide(color: const Color(0xFFF59E0B).withValues(alpha: 0.4)),
          right: BorderSide(color: const Color(0xFFF59E0B).withValues(alpha: 0.4)),
          bottom: BorderSide(color: const Color(0xFFF59E0B).withValues(alpha: 0.4)),
        ),
      ),
      child: Row(
        children: [
          const Icon(Icons.warning_amber_rounded, color: Color(0xFFF59E0B), size: 20),
          const SizedBox(width: 10),
          Expanded(
            child: Text(
              message,
              style: const TextStyle(color: Color(0xFFF59E0B), fontSize: 12),
            ),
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
        color: const Color(0xFF007DFE).withValues(alpha: 0.1),
        borderRadius: BorderRadius.circular(10),
        border: Border(
          left: const BorderSide(color: Color(0xFF00E5FF), width: 3),
          top: BorderSide(color: const Color(0xFF007DFE).withValues(alpha: 0.3)),
          right: BorderSide(color: const Color(0xFF007DFE).withValues(alpha: 0.3)),
          bottom: BorderSide(color: const Color(0xFF007DFE).withValues(alpha: 0.3)),
        ),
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

/// Custom painter for the corner reticle overlay on the viewfinder
class _CornerReticlePainter extends CustomPainter {
  final Color color;
  final double strokeWidth;
  final double cornerLength;
  final double padding;

  const _CornerReticlePainter({
    required this.color,
    required this.strokeWidth,
    required this.cornerLength,
    required this.padding,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..color = color
      ..strokeWidth = strokeWidth
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round;

    final left = padding;
    final top = padding;
    final right = size.width - padding;
    final bottom = size.height - padding;
    final len = cornerLength;

    // Top-left
    canvas.drawLine(Offset(left, top + len), Offset(left, top), paint);
    canvas.drawLine(Offset(left, top), Offset(left + len, top), paint);

    // Top-right
    canvas.drawLine(Offset(right - len, top), Offset(right, top), paint);
    canvas.drawLine(Offset(right, top), Offset(right, top + len), paint);

    // Bottom-left
    canvas.drawLine(Offset(left, bottom - len), Offset(left, bottom), paint);
    canvas.drawLine(Offset(left, bottom), Offset(left + len, bottom), paint);

    // Bottom-right
    canvas.drawLine(Offset(right - len, bottom), Offset(right, bottom), paint);
    canvas.drawLine(Offset(right, bottom), Offset(right, bottom - len), paint);
  }

  @override
  bool shouldRepaint(_CornerReticlePainter oldDelegate) =>
      oldDelegate.color != color ||
      oldDelegate.strokeWidth != strokeWidth ||
      oldDelegate.cornerLength != cornerLength ||
      oldDelegate.padding != padding;
}
