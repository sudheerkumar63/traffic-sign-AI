import 'dart:async';
import 'dart:convert';
import 'dart:ui' as ui;

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter_tts/flutter_tts.dart';
import 'package:provider/provider.dart';

import '../services/api_service.dart';
import '../services/offline_inference_service.dart';

// ---------------------------------------------------------------------------
// Live Camera Detection Screen
// ---------------------------------------------------------------------------

class LiveCameraScreen extends StatefulWidget {
  const LiveCameraScreen({super.key});

  @override
  State<LiveCameraScreen> createState() => _LiveCameraScreenState();
}

class _LiveCameraScreenState extends State<LiveCameraScreen>
    with WidgetsBindingObserver {
  // ── Camera ──────────────────────────────────────────────────────────────
  CameraController? _controller;
  List<CameraDescription> _cameras = [];
  bool _cameraReady = false;

  // ── Detection state ─────────────────────────────────────────────────────
  List<Map<String, dynamic>> _detections = [];
  bool _isProcessing = false;
  bool _isCapturing = false;
  Timer? _captureTimer;
  int _fps = 2; // 1, 2, or 5
  int _framesProcessed = 0;
  int _framesSkipped = 0;
  double _latencyMs = 0;
  String? _lastTimestamp;
  String? _error;
  bool _isOfflineMode = false;

  // ── TTS ──────────────────────────────────────────────────────────────────
  FlutterTts? _tts;
  bool _voiceEnabled = true;
  bool _muted = false;
  final double _volume = 1.0;
  int? _lastAnnouncedClassId;
  DateTime? _lastAnnouncedTime;
  String? _lastAnnouncedText;

  // ── Lifecycle ────────────────────────────────────────────────────────────

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _initCamera();
    _initTts();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _captureTimer?.cancel();
    _controller?.dispose();
    _tts?.stop();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (_controller == null || !_controller!.value.isInitialized) return;
    if (state == AppLifecycleState.inactive) {
      _stopCapturing();
      _controller?.dispose();
    } else if (state == AppLifecycleState.resumed) {
      _initCamera();
    }
  }

  // ── Initialisation ───────────────────────────────────────────────────────

  Future<void> _initCamera() async {
    try {
      _cameras = await availableCameras();
      if (_cameras.isEmpty) {
        setState(() => _error = 'No cameras found on this device');
        return;
      }
      _controller = CameraController(
        _cameras.first,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.jpeg,
      );
      await _controller!.initialize();
      if (mounted) setState(() => _cameraReady = true);
    } catch (e) {
      if (mounted) setState(() => _error = 'Camera error: $e');
    }
  }

  Future<void> _initTts() async {
    _tts = FlutterTts();
    await _tts?.setLanguage('en-US');
    await _tts?.setSpeechRate(0.5);
    await _tts?.setPitch(1.0);
    await _tts?.setVolume(_volume);
  }

  // ── Capture loop ─────────────────────────────────────────────────────────

  void _startCapturing() {
    if (_isCapturing) return;
    final intervalMs = (1000 / _fps).round();
    _captureTimer =
        Timer.periodic(Duration(milliseconds: intervalMs), (_) => _captureAndSend());
    setState(() => _isCapturing = true);
  }

  void _stopCapturing() {
    _captureTimer?.cancel();
    _captureTimer = null;
    setState(() {
      _isCapturing = false;
      _isProcessing = false;
    });
  }

  Future<void> _captureAndSend() async {
    if (_isProcessing || !_cameraReady || _controller == null) {
      setState(() => _framesSkipped++);
      return;
    }
    _isProcessing = true;
    final sw = Stopwatch()..start();
    try {
      final XFile file = await _controller!.takePicture();
      final bytes = await file.readAsBytes();

      final api = Provider.of<ApiService>(context, listen: false);
      final offline = Provider.of<OfflineInferenceService>(context, listen: false);

      if (_isOfflineMode || api.forceOffline) {
        // Full Offline On-Device Mode
        final off = await offline.predictImage(bytes, source: "offline_camera");
        sw.stop();
        if (off != null) {
          _processOfflineResult(off, sw.elapsedMilliseconds.toDouble());
        } else {
          _processResult({
            'status': 'NOT_A_TRAFFIC_SIGN',
            'is_traffic_sign': false,
            'message': "It's not a traffic sign."
          }, sw.elapsedMilliseconds.toDouble());
        }
      } else {
        // Online Mode with automatic offline fallback
        try {
          final b64 = base64Encode(bytes);
          final result = await api.liveDetect(b64);
          sw.stop();
          _processResult(result, sw.elapsedMilliseconds.toDouble());
        } catch (netErr) {
          // Fallback to on-device inference automatically
          final off = await offline.predictImage(bytes, source: "offline_camera");
          sw.stop();
          if (off != null) {
            _processOfflineResult(off, sw.elapsedMilliseconds.toDouble());
            if (!_isOfflineMode && mounted) {
              setState(() => _isOfflineMode = true);
            }
          } else {
            _processResult({
              'status': 'NOT_A_TRAFFIC_SIGN',
              'is_traffic_sign': false,
              'message': "It's not a traffic sign."
            }, sw.elapsedMilliseconds.toDouble());
          }
        }
      }
    } catch (e) {
      sw.stop();
      if (mounted) setState(() => _error = e.toString());
    } finally {
      _isProcessing = false;
    }
  }

  void _processOfflineResult(OfflinePredictionResult off, double latencyMs) {
    if (!mounted) return;
    final det = {
      'sign_detected': true,
      'detection_method': 'on_device_onnx',
      'bounding_box': off.boundingBox ?? {'x': 0, 'y': 0, 'w': 100, 'h': 100, 'frame_width': 100, 'frame_height': 100},
      'class_id': off.classId,
      'class_name': off.className,
      'category': off.category,
      'confidence': off.confidence,
      'confidence_percentage': off.confidencePercentage,
      'entropy': off.entropy,
      'margin': off.margin,
      'top5': off.top5,
      'readability_warning': off.readabilityWarning,
      'cropped_sign_base64': off.croppedBytes != null ? base64Encode(off.croppedBytes!) : null,
      'is_offline': true,
    };

    setState(() {
      _detections = [det];
      _framesProcessed++;
      _latencyMs = latencyMs;
      _lastTimestamp = DateTime.now().toUtc().toIso8601String();
      _error = null;
    });

    _announceDetection([det]);
  }

  void _processResult(Map<String, dynamic> result, double latencyMs) {
    if (!mounted) return;

    // Handle NOT_A_TRAFFIC_SIGN: server validated and rejected all detections
    final status = result['status'] as String? ?? '';
    if (status == 'NOT_A_TRAFFIC_SIGN' || result['is_traffic_sign'] == false) {
      setState(() {
        _detections = [{
          'sign_detected': false,
          'status': 'NOT_A_TRAFFIC_SIGN',
          'class_name': "It's not a traffic sign.",
          'readability_warning': "It's not a traffic sign.",
          'confidence': 0.0,
          'is_not_a_sign': true,
        }];
        _framesProcessed++;
        _latencyMs = latencyMs;
        _lastTimestamp = result['timestamp'] as String?;
        _error = null;
      });
      return;
    }

    final rawDetections = result['detections'] as List<dynamic>? ?? [];
    final detections = rawDetections
        .map((d) => Map<String, dynamic>.from(d as Map))
        // Client-side filter: skip any detection that slipped through without valid class
        .where((d) => d['sign_detected'] == true && d['class_id'] != null)
        .toList();

    setState(() {
      _detections = detections;
      _framesProcessed++;
      _latencyMs = latencyMs;
      _lastTimestamp = result['timestamp'] as String?;
      _error = null;
    });

    if (detections.isNotEmpty) {
      _announceDetection(detections);
    }
  }

  // ── TTS ──────────────────────────────────────────────────────────────────

  Future<void> _announceDetection(List<Map<String, dynamic>> detections) async {
    if (!_voiceEnabled || _muted || detections.isEmpty) return;

    final now = DateTime.now();
    final primary = detections[0];
    final classId = (primary['class_id'] as num?)?.toInt() ?? -1;
    final className = primary['class_name'] as String? ?? 'Unknown sign';
    final confidence = (primary['confidence'] as num?)?.toDouble() ?? 0.0;

    // 3-second cooldown for same sign class
    if (_lastAnnouncedClassId == classId &&
        _lastAnnouncedTime != null &&
        now.difference(_lastAnnouncedTime!).inSeconds < 3) return;

    String text;
    if (confidence < 0.60) {
      text = 'Traffic sign detected, but recognition is uncertain';
    } else if (detections.length > 1) {
      final names =
          detections.take(3).map((d) => d['class_name'] as String? ?? '').join(', ');
      text = 'Multiple signs detected: $names';
    } else {
      text = className;
    }

    await _tts?.setVolume(_volume);
    await _tts?.speak(text);
    if (mounted) {
      setState(() {
        _lastAnnouncedClassId = classId;
        _lastAnnouncedTime = now;
        _lastAnnouncedText = text;
      });
    }
  }

  // ── UI helpers ───────────────────────────────────────────────────────────

  Widget _buildStatusBar() {
    final items = <_StatusChip>[
      _StatusChip(
        label: _cameraReady ? 'Camera Ready' : 'Camera Init…',
        color: _cameraReady ? Colors.greenAccent : Colors.amberAccent,
        icon: Icons.videocam,
      ),
      _StatusChip(
        label: _isCapturing ? 'Detecting' : 'Stopped',
        color: _isCapturing ? const Color(0xFF0C8EE9) : Colors.white38,
        icon: _isCapturing ? Icons.radar : Icons.stop_circle_outlined,
      ),
      _StatusChip(
        label: _voiceEnabled
            ? (_muted ? 'Muted' : 'Voice On')
            : 'Voice Off',
        color: _voiceEnabled && !_muted ? Colors.cyanAccent : Colors.white38,
        icon: _voiceEnabled
            ? (_muted ? Icons.mic_off : Icons.volume_up)
            : Icons.volume_off,
      ),
      _StatusChip(
        label: _isOfflineMode ? 'OFFLINE (ONNX)' : 'ONLINE (Cloud)',
        color: _isOfflineMode ? Colors.orangeAccent : Colors.greenAccent,
        icon: _isOfflineMode ? Icons.wifi_off : Icons.cloud_done,
      ),
    ];

    return Container(
      decoration: const BoxDecoration(
        color: Color(0xFF0A101D),
        border: Border(bottom: BorderSide(color: Color(0xFF1A263D))),
      ),
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
      child: Wrap(
        spacing: 8,
        runSpacing: 4,
        children: items.map((c) => _buildChip(c)).toList(),
      ),
    );
  }

  Widget _buildChip(_StatusChip c) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Icon(c.icon, size: 12, color: c.color),
        const SizedBox(width: 4),
        Text(
          c.label,
          style: TextStyle(
              fontSize: 10,
              color: c.color,
              fontFamily: 'monospace',
              fontWeight: FontWeight.bold),
        ),
      ],
    );
  }

  Widget _buildCameraPlaceholder() {
    return Container(
      color: const Color(0xFF070B14),
      child: Center(
        child: _error != null
            ? Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  const Icon(Icons.error_outline, color: Colors.redAccent, size: 40),
                  const SizedBox(height: 8),
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 24),
                    child: Text(
                      _error!,
                      style:
                          const TextStyle(color: Colors.redAccent, fontSize: 12),
                      textAlign: TextAlign.center,
                    ),
                  ),
                ],
              )
            : const Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  CircularProgressIndicator(
                      color: Color(0xFF0C8EE9), strokeWidth: 2),
                  SizedBox(height: 12),
                  Text('Initialising camera…',
                      style: TextStyle(color: Colors.white38, fontSize: 12)),
                ],
              ),
      ),
    );
  }

  Widget _buildTelemetryOverlay() {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
      decoration: BoxDecoration(
        color: Colors.black54,
        borderRadius: BorderRadius.circular(6),
      ),
      child: Text(
        '${_fps} FPS  ·  ${_latencyMs.toStringAsFixed(0)}ms  ·  '
        '${_framesProcessed} ok  ·  ${_framesSkipped} skip',
        style: const TextStyle(
            color: Colors.white70, fontSize: 10, fontFamily: 'monospace'),
      ),
    );
  }

  Widget _buildControlsRow() {
    const fpsOptions = [1, 2, 5];
    return Container(
      color: const Color(0xFF0F172A),
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      child: Wrap(
        spacing: 8,
        runSpacing: 8,
        alignment: WrapAlignment.center,
        children: [
          Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Text('FPS',
                  style: TextStyle(
                      color: Colors.white38, fontSize: 11, fontFamily: 'monospace')),
              const SizedBox(width: 8),
              ...fpsOptions.map((f) {
                final selected = _fps == f;
                return Padding(
                  padding: const EdgeInsets.only(right: 6),
                  child: GestureDetector(
                    onTap: () {
                      setState(() => _fps = f);
                      if (_isCapturing) {
                        _stopCapturing();
                        Future.delayed(const Duration(milliseconds: 50),
                            _startCapturing);
                      }
                    },
                    child: Container(
                      padding:
                          const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                      decoration: BoxDecoration(
                        color: selected
                            ? const Color(0xFF0C8EE9)
                            : const Color(0xFF1E293B),
                        borderRadius: BorderRadius.circular(8),
                        border: Border.all(
                          color: selected
                              ? const Color(0xFF0C8EE9)
                              : const Color(0xFF334155),
                        ),
                      ),
                      child: Text(
                        '${f}x',
                        style: TextStyle(
                            color: selected ? Colors.white : Colors.white54,
                            fontSize: 12,
                            fontWeight: FontWeight.bold),
                      ),
                    ),
                  ),
                );
              }),
            ],
          ),
          ElevatedButton.icon(
            onPressed: _cameraReady
                ? (_isCapturing ? _stopCapturing : _startCapturing)
                : null,
            icon: Icon(
                _isCapturing ? Icons.stop : Icons.play_arrow,
                size: 16),
            label: Text(_isCapturing ? 'Stop' : 'Start'),
            style: ElevatedButton.styleFrom(
              backgroundColor: _isCapturing
                  ? Colors.redAccent
                  : const Color(0xFF0C8EE9),
              foregroundColor: Colors.white,
              padding:
                  const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
              shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(10)),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildDetectionsPanel() {
    return Container(
      color: const Color(0xFF090D16),
      child: Column(
        children: [
          // Header
          Container(
            color: const Color(0xFF0A101D),
            child: Padding(
              padding: const EdgeInsets.fromLTRB(12, 10, 12, 4),
              child: Row(
                children: [
                  const Text('DETECTIONS',
                      style: TextStyle(
                          fontSize: 10,
                          fontWeight: FontWeight.bold,
                          letterSpacing: 1.2,
                          color: Color(0xFF64748B),
                          fontFamily: 'monospace')),
                  const Spacer(),
                  if (_lastAnnouncedText != null)
                    Container(
                      padding:
                          const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                      decoration: BoxDecoration(
                        color: const Color(0xFF131B2E),
                        borderRadius: BorderRadius.circular(6),
                      ),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          const Icon(Icons.volume_up,
                              size: 10, color: Colors.cyanAccent),
                          const SizedBox(width: 4),
                          Text(
                            _lastAnnouncedText!,
                            style: const TextStyle(
                                fontSize: 10, color: Colors.cyanAccent),
                          ),
                        ],
                      ),
                    ),
                ],
              ),
            ),
          ),
          const Divider(height: 1, color: Color(0xFF1E293B)),
          Expanded(
            child: _detections.isEmpty
                ? _buildNoDetectionPlaceholder()
                : ListView.builder(
                    padding: const EdgeInsets.all(8),
                    itemCount: _detections.length,
                    itemBuilder: (ctx, i) =>
                        _buildDetectionCard(_detections[i], i),
                  ),
          ),
        ],
      ),
    );
  }

  Widget _buildNoDetectionPlaceholder() {
    return Center(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(
            _isCapturing ? Icons.search : Icons.videocam_off,
            color: Colors.white24,
            size: 32,
          ),
          const SizedBox(height: 8),
          Text(
            _isCapturing
                ? 'Point camera at a traffic sign'
                : 'Press Start to begin detection',
            style: const TextStyle(color: Colors.white38, fontSize: 12),
          ),
        ],
      ),
    );
  }

  Widget _buildDetectionCard(Map<String, dynamic> det, int index) {
    // Special NOT_A_TRAFFIC_SIGN indicator card
    if (det['is_not_a_sign'] == true) {
      return Container(
        margin: const EdgeInsets.only(bottom: 8),
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
        decoration: BoxDecoration(
          color: Colors.red.shade900.withValues(alpha: 0.2),
          borderRadius: BorderRadius.circular(12),
          border: Border.all(color: Colors.redAccent.withValues(alpha: 0.6)),
        ),
        child: const Row(
          children: [
            Icon(Icons.cancel_outlined, color: Colors.redAccent, size: 22),
            SizedBox(width: 10),
            Expanded(
              child: Text(
                "It's not a traffic sign.",
                style: TextStyle(color: Colors.redAccent, fontSize: 13, fontWeight: FontWeight.bold),
              ),
            ),
          ],
        ),
      );
    }

    final colors = [
      Colors.greenAccent,
      Colors.yellowAccent,
      Colors.cyanAccent,
      Colors.orangeAccent,
      Colors.purpleAccent,
    ];
    final color = colors[index % colors.length];
    final className = det['class_name'] as String? ?? 'Unknown';
    final classId = (det['class_id'] as num?)?.toInt() ?? -1;
    final confidence = (det['confidence'] as num?)?.toDouble() ?? 0.0;
    final category = det['category'] as String? ?? '—';
    final warning = det['readability_warning'] as String?;
    final isOffline = det['is_offline'] == true;

    return Container(
      margin: const EdgeInsets.only(bottom: 8),
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: const Color(0xFF0E1626),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: color.withValues(alpha: 0.5)),
      ),
      child: Row(
        children: [
          // Index badge
          Container(
            width: 28,
            height: 28,
            decoration: BoxDecoration(
              color: color.withValues(alpha: 0.15),
              borderRadius: BorderRadius.circular(8),
            ),
            child: Center(
              child: Text('${index + 1}',
                  style: TextStyle(
                      color: color,
                      fontSize: 12,
                      fontWeight: FontWeight.bold)),
            ),
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(className,
                    style: const TextStyle(
                        color: Colors.white,
                        fontSize: 13,
                        fontWeight: FontWeight.bold)),
                const SizedBox(height: 4),
                // Confidence bar
                ClipRRect(
                  borderRadius: BorderRadius.circular(3),
                  child: LinearProgressIndicator(
                    value: confidence.clamp(0.0, 1.0),
                    backgroundColor: const Color(0xFF1E293B),
                    valueColor: AlwaysStoppedAnimation<Color>(color),
                    minHeight: 4,
                  ),
                ),
                const SizedBox(height: 4),
                Row(
                  children: [
                    Text('ID $classId',
                        style: const TextStyle(
                            fontSize: 10,
                            color: Colors.white38,
                            fontFamily: 'monospace')),
                    const SizedBox(width: 8),
                    Text(category,
                        style: const TextStyle(
                            fontSize: 10, color: Colors.white38)),
                    if (isOffline) ...[
                      const SizedBox(width: 8),
                      Container(
                        padding: const EdgeInsets.symmetric(
                            horizontal: 5, vertical: 1),
                        decoration: BoxDecoration(
                          color: Colors.orangeAccent.withValues(alpha: 0.15),
                          borderRadius: BorderRadius.circular(4),
                          border: Border.all(
                              color: Colors.orangeAccent.withValues(alpha: 0.5),
                              width: 0.5),
                        ),
                        child: const Text('OFFLINE ONNX',
                            style: TextStyle(
                                fontSize: 9,
                                color: Colors.orangeAccent,
                                fontWeight: FontWeight.bold)),
                      ),
                    ],
                    if (warning != null) ...[
                      const SizedBox(width: 8),
                      Container(
                        padding: const EdgeInsets.symmetric(
                            horizontal: 4, vertical: 1),
                        decoration: BoxDecoration(
                          color: Colors.amberAccent.withValues(alpha: 0.15),
                          borderRadius: BorderRadius.circular(4),
                        ),
                        child: Text(warning,
                            style: const TextStyle(
                                fontSize: 9, color: Colors.amberAccent)),
                      ),
                    ],
                  ],
                ),
              ],
            ),
          ),
          const SizedBox(width: 8),
          Text(
            '${(confidence * 100).toStringAsFixed(1)}%',
            style: TextStyle(
                color: color,
                fontSize: 13,
                fontWeight: FontWeight.bold,
                fontFamily: 'monospace'),
          ),
        ],
      ),
    );
  }

  // ── Build ────────────────────────────────────────────────────────────────

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF090D16),
      appBar: AppBar(
        backgroundColor: const Color(0xFF0A101D),
        elevation: 0,
        title: const Text(
          'Live Detection',
          style: TextStyle(
              fontSize: 15, fontWeight: FontWeight.bold, color: Colors.white),
        ),
        bottom: const PreferredSize(
          preferredSize: Size.fromHeight(1),
          child: Divider(height: 1, color: Color(0xFF1A263D)),
        ),
        actions: [
          // Voice toggle
          IconButton(
            tooltip: _voiceEnabled ? 'Disable voice' : 'Enable voice',
            icon: Icon(
              _voiceEnabled ? Icons.volume_up : Icons.volume_off,
              color: _voiceEnabled ? Colors.cyanAccent : Colors.white38,
              size: 20,
            ),
            onPressed: () => setState(() => _voiceEnabled = !_voiceEnabled),
          ),
          // Mute toggle
          IconButton(
            tooltip: _muted ? 'Unmute' : 'Mute',
            icon: Icon(
              _muted ? Icons.mic_off : Icons.mic,
              color: _muted ? Colors.amberAccent : Colors.white54,
              size: 20,
            ),
            onPressed: () => setState(() => _muted = !_muted),
          ),
          // Online / Offline Mode Toggle
          IconButton(
            tooltip: _isOfflineMode ? 'Switch to Online Cloud API' : 'Switch to Offline On-Device ONNX',
            icon: Icon(
              _isOfflineMode ? Icons.wifi_off : Icons.cloud_done,
              color: _isOfflineMode ? Colors.orangeAccent : Colors.greenAccent,
              size: 20,
            ),
            onPressed: () {
              setState(() => _isOfflineMode = !_isOfflineMode);
              ScaffoldMessenger.of(context).showSnackBar(
                SnackBar(
                  content: Text(_isOfflineMode
                      ? 'Switched to OFFLINE Mode (On-Device ONNX Engine)'
                      : 'Switched to ONLINE Mode (Cloud API)'),
                  duration: const Duration(seconds: 2),
                  backgroundColor: _isOfflineMode ? const Color(0xFFD97706) : const Color(0xFF0C8EE9),
                ),
              );
            },
          ),
        ],
      ),
      body: Column(
        children: [
          _buildStatusBar(),

          // Camera viewfinder
          Expanded(
            flex: 3,
            child: Stack(
              fit: StackFit.expand,
              children: [
                if (_cameraReady && _controller != null)
                  CameraPreview(_controller!)
                else
                  _buildCameraPlaceholder(),

                // Bounding box overlay
                if (_cameraReady && _controller != null)
                  CustomPaint(
                    painter: SignBoundingBoxPainter(
                      detections: _detections,
                      frameSize: Size(
                        _controller!.value.previewSize?.height ?? 640,
                        _controller!.value.previewSize?.width ?? 480,
                      ),
                    ),
                  ),

                // Telemetry overlay
                Positioned(
                  bottom: 8,
                  left: 8,
                  child: _buildTelemetryOverlay(),
                ),

                // Error banner
                if (_error != null && _cameraReady)
                  Positioned(
                    top: 8,
                    left: 8,
                    right: 8,
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                          horizontal: 10, vertical: 6),
                      decoration: BoxDecoration(
                        color: Colors.redAccent.withValues(alpha: 0.85),
                        borderRadius: BorderRadius.circular(8),
                      ),
                      child: Text(_error!,
                          style: const TextStyle(
                              color: Colors.white, fontSize: 11)),
                    ),
                  ),
              ],
            ),
          ),

          _buildControlsRow(),

          Expanded(
            flex: 2,
            child: _buildDetectionsPanel(),
          ),
        ],
      ),
    );
  }
}

// ---------------------------------------------------------------------------
// Bounding Box Painter
// ---------------------------------------------------------------------------

class SignBoundingBoxPainter extends CustomPainter {
  final List<Map<String, dynamic>> detections;
  final Size frameSize;

  const SignBoundingBoxPainter(
      {required this.detections, required this.frameSize});

  @override
  void paint(Canvas canvas, Size size) {
    final colors = [
      Colors.greenAccent,
      Colors.yellowAccent,
      Colors.cyanAccent,
      Colors.orangeAccent,
      Colors.purpleAccent,
    ];

    for (int i = 0; i < detections.length && i < 5; i++) {
      final det = detections[i];
      final bbox = det['bounding_box'] as Map<String, dynamic>?;
      if (bbox == null) continue;

      final frameW = (bbox['frame_width'] as num?)?.toDouble() ?? frameSize.width;
      final frameH = (bbox['frame_height'] as num?)?.toDouble() ?? frameSize.height;
      final scaleX = size.width / frameW;
      final scaleY = size.height / frameH;

      final rect = Rect.fromLTWH(
        (bbox['x'] as num).toDouble() * scaleX,
        (bbox['y'] as num).toDouble() * scaleY,
        (bbox['w'] as num).toDouble() * scaleX,
        (bbox['h'] as num).toDouble() * scaleY,
      );

      final color = colors[i % colors.length];
      final boxPaint = Paint()
        ..color = color
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.5;
      canvas.drawRect(rect, boxPaint);

      // Corner accent
      final cornerPaint = Paint()
        ..color = color
        ..style = PaintingStyle.stroke
        ..strokeWidth = 4.0
        ..strokeCap = StrokeCap.round;
      const cl = 10.0;
      // TL
      canvas.drawLine(rect.topLeft, rect.topLeft + const Offset(cl, 0), cornerPaint);
      canvas.drawLine(rect.topLeft, rect.topLeft + const Offset(0, cl), cornerPaint);
      // TR
      canvas.drawLine(rect.topRight, rect.topRight + const Offset(-cl, 0), cornerPaint);
      canvas.drawLine(rect.topRight, rect.topRight + const Offset(0, cl), cornerPaint);
      // BL
      canvas.drawLine(rect.bottomLeft, rect.bottomLeft + const Offset(cl, 0), cornerPaint);
      canvas.drawLine(rect.bottomLeft, rect.bottomLeft + const Offset(0, -cl), cornerPaint);
      // BR
      canvas.drawLine(rect.bottomRight, rect.bottomRight + const Offset(-cl, 0), cornerPaint);
      canvas.drawLine(rect.bottomRight, rect.bottomRight + const Offset(0, -cl), cornerPaint);

      // Label
      final confidence = (det['confidence'] as num?)?.toDouble() ?? 0.0;
      final label =
          '${det['class_name']} ${(confidence * 100).toStringAsFixed(0)}%';
      final tp = TextPainter(
        text: TextSpan(
          text: label,
          style: TextStyle(
            color: color,
            fontSize: 11,
            fontWeight: FontWeight.bold,
            backgroundColor: const Color(0xCC000000),
          ),
        ),
        textDirection: ui.TextDirection.ltr,
      );
      tp.layout(maxWidth: size.width);
      final labelY = rect.top - 16;
      tp.paint(canvas, Offset(rect.left + 2, labelY < 0 ? rect.top + 2 : labelY));
    }

    // Reticle when no signs detected
    if (detections.isEmpty) {
      final center = Offset(size.width / 2, size.height / 2);
      final reticlePaint = Paint()
        ..color = Colors.white38
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.5;
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromCenter(center: center, width: 180, height: 180),
          const Radius.circular(12),
        ),
        reticlePaint,
      );
      // Cross-hair
      canvas.drawLine(
          center - const Offset(10, 0), center + const Offset(10, 0), reticlePaint);
      canvas.drawLine(
          center - const Offset(0, 10), center + const Offset(0, 10), reticlePaint);
    }
  }

  @override
  bool shouldRepaint(SignBoundingBoxPainter old) =>
      old.detections != detections || old.frameSize != frameSize;
}

// ---------------------------------------------------------------------------
// Helper data class
// ---------------------------------------------------------------------------

class _StatusChip {
  final String label;
  final Color color;
  final IconData icon;
  const _StatusChip(
      {required this.label, required this.color, required this.icon});
}
