import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:provider/provider.dart';
import '../services/api_service.dart';

class ImageEnhancementScreen extends StatefulWidget {
  const ImageEnhancementScreen({super.key});

  @override
  State<ImageEnhancementScreen> createState() => _ImageEnhancementScreenState();
}

class _ImageEnhancementScreenState extends State<ImageEnhancementScreen> {
  final ImagePicker _picker = ImagePicker();
  Map<String, dynamic>? _result;
  bool _loading = false;
  String? _error;

  Future<void> _pickAndEnhance(ImageSource source) async {
    final api = Provider.of<ApiService>(context, listen: false);
    setState(() {
      _error = null;
      _result = null;
    });

    try {
      final file = await _picker.pickImage(source: source, maxWidth: 800, maxHeight: 800);
      if (file != null) {
        if (mounted) setState(() => _loading = true);
        final bytes = await file.readAsBytes();
        final res = await api.predictImageBytes(bytes, file.name, enhance: true, source: 'mobile_enhancer');
        if (mounted) setState(() => _result = res);
      }
    } catch (e) {
      if (mounted) setState(() => _error = e.toString().replaceAll('Exception: ', ''));
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF070B14),
      appBar: AppBar(
        backgroundColor: const Color(0xFF0A101D),
        title: const Text('AI Image Restoration & 4-View', style: TextStyle(fontSize: 16, color: Colors.white)),
        bottom: PreferredSize(
          preferredSize: const Size.fromHeight(1),
          child: Container(height: 1, color: const Color(0xFF1A263D)),
        ),
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Controls Card
            Container(
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: const Color(0xFF0E1626),
                borderRadius: BorderRadius.circular(16),
                border: Border.all(color: const Color(0xFF1A263D)),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text(
                    'AI TRAFFIC SIGN RESTORATION',
                    style: TextStyle(fontSize: 11, fontWeight: FontWeight.bold, color: Colors.white38, letterSpacing: 1.1),
                  ),
                  const SizedBox(height: 6),
                  const Text(
                    'Restores blurry, rainy, dark, noisy, or foggy signs via PyTorch Residual U-Net and CLAHE, then evaluates GTSRB predictions on both images.',
                    style: TextStyle(fontSize: 12, color: Color(0xFF94A3B8), height: 1.4),
                  ),
                  const SizedBox(height: 14),
                  Row(
                    children: [
                      Expanded(
                        child: ElevatedButton.icon(
                          onPressed: _loading ? null : () => _pickAndEnhance(ImageSource.camera),
                          icon: const Icon(Icons.camera_alt, size: 16),
                          label: const Text('Capture Camera', style: TextStyle(fontSize: 12)),
                          style: ElevatedButton.styleFrom(
                            backgroundColor: const Color(0xFF007DFE),
                            foregroundColor: Colors.white,
                            padding: const EdgeInsets.symmetric(vertical: 12),
                            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                          ),
                        ),
                      ),
                      const SizedBox(width: 10),
                      Expanded(
                        child: OutlinedButton.icon(
                          onPressed: _loading ? null : () => _pickAndEnhance(ImageSource.gallery),
                          icon: const Icon(Icons.photo_library, size: 16),
                          label: const Text('Pick Gallery', style: TextStyle(fontSize: 12)),
                          style: OutlinedButton.styleFrom(
                            foregroundColor: Colors.white,
                            side: const BorderSide(color: Color(0xFF1A263D)),
                            padding: const EdgeInsets.symmetric(vertical: 12),
                            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                          ),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
            const SizedBox(height: 16),

            if (_loading) ...[
              const Center(
                child: Padding(
                  padding: EdgeInsets.all(24.0),
                  child: Column(
                    children: [
                      CircularProgressIndicator(color: Color(0xFF007DFE)),
                      SizedBox(height: 12),
                      Text('Running AI restoration & dual GTSRB classification...', style: TextStyle(color: Colors.white70, fontSize: 12)),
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
                ),
                child: Text(_error!, style: const TextStyle(color: Colors.redAccent, fontSize: 12)),
              ),
              const SizedBox(height: 16),
            ],

            if (_result == null && !_loading) ...[
              Container(
                padding: const EdgeInsets.all(24),
                decoration: BoxDecoration(
                  color: const Color(0xFF0E1626),
                  borderRadius: BorderRadius.circular(16),
                  border: Border.all(color: const Color(0xFF1A263D)),
                ),
                child: const Column(
                  children: [
                    Icon(Icons.auto_awesome, size: 40, color: Color(0xFF38BDF8)),
                    SizedBox(height: 12),
                    Text(
                      'Select an image to inspect 4-view comparison:\n1. Original image\n2. AI-restored image\n3. Image-quality metrics\n4. Dual recognition results & confidence delta',
                      style: TextStyle(color: Colors.white70, fontSize: 12, height: 1.5),
                      textAlign: TextAlign.center,
                    ),
                  ],
                ),
              ),
            ],

            // 4-VIEW COMPARISON DISPLAY
            if (_result != null) ...[
              _buildFourViews(_result!),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildFourViews(Map<String, dynamic> data) {
    final origB64 = data['original_image_base64'];
    final enhB64 = data['enhanced_image_base64'];
    final quality = data['image_quality'];
    final metrics = quality['metrics'];
    final origPred = data['original_prediction'];
    final enhPred = data['enhanced_prediction'];
    final comp = data['prediction_comparison'];
    final warning = data['readability_warning'];

    final isInsufficient = warning == 'Image quality insufficient for reliable recognition.' ||
        (quality['readability_score'] as num) < 25 ||
        quality['insufficient_for_recognition'] == true;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        // Critical Insufficient Quality Warning
        if (isInsufficient)
          Container(
            padding: const EdgeInsets.all(12),
            margin: const EdgeInsets.only(bottom: 14),
            decoration: BoxDecoration(
              color: Colors.red.withValues(alpha: 0.25),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: Colors.redAccent),
            ),
            child: const Row(
              children: [
                Icon(Icons.dangerous_rounded, color: Colors.redAccent, size: 24),
                SizedBox(width: 8),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'Image quality insufficient for reliable recognition.',
                        style: TextStyle(color: Colors.redAccent, fontWeight: FontWeight.bold, fontSize: 12),
                      ),
                      SizedBox(height: 2),
                      Text(
                        'Severe optical blur, noise or darkness detected. Sign geometry cannot be verified reliably.',
                        style: TextStyle(color: Colors.white70, fontSize: 10),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          )
        else if ((quality['readability_score'] as num) < 50 || warning != null)
          Container(
            padding: const EdgeInsets.all(12),
            margin: const EdgeInsets.only(bottom: 14),
            decoration: BoxDecoration(
              color: Colors.amber.withValues(alpha: 0.15),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: Colors.amberAccent.withValues(alpha: 0.5)),
            ),
            child: Row(
              children: [
                const Icon(Icons.warning_amber_rounded, color: Colors.amberAccent, size: 20),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    warning ?? 'Readability Degraded (${quality['readability_score']}/100): Optical blur or atmospheric haze detected.',
                    style: const TextStyle(color: Colors.amberAccent, fontSize: 11),
                  ),
                ),
              ],
            ),
          ),

        // AI Restoration Impact Badge
        if (comp != null && enhPred != null)
          Container(
            padding: const EdgeInsets.all(12),
            margin: const EdgeInsets.only(bottom: 14),
            decoration: BoxDecoration(
              color: comp['status'] == 'improved'
                  ? Colors.green.withValues(alpha: 0.15)
                  : comp['status'] == 'reduced'
                  ? Colors.amber.withValues(alpha: 0.15)
                  : const Color(0xFF0E1626),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(
                color: comp['status'] == 'improved'
                    ? Colors.greenAccent.withValues(alpha: 0.4)
                    : comp['status'] == 'reduced'
                    ? Colors.amberAccent.withValues(alpha: 0.4)
                    : const Color(0xFF1A263D),
              ),
            ),
            child: Row(
              children: [
                Icon(
                  comp['status'] == 'improved'
                      ? Icons.trending_up
                      : comp['status'] == 'reduced'
                      ? Icons.trending_down
                      : Icons.auto_awesome,
                  color: comp['status'] == 'improved'
                      ? Colors.greenAccent
                      : comp['status'] == 'reduced'
                      ? Colors.amberAccent
                      : const Color(0xFF38BDF8),
                  size: 20,
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        comp['status'] == 'improved'
                            ? 'AI RESTORATION IMPROVED CONFIDENCE'
                            : comp['status'] == 'reduced'
                            ? 'AI RESTORATION REDUCED CONFIDENCE'
                            : 'AI RESTORATION COMPLETED',
                        style: TextStyle(
                          fontSize: 10,
                          fontWeight: FontWeight.bold,
                          color: comp['status'] == 'improved'
                              ? Colors.greenAccent
                              : comp['status'] == 'reduced'
                              ? Colors.amberAccent
                              : Colors.white70,
                          letterSpacing: 0.8,
                        ),
                      ),
                      const SizedBox(height: 2),
                      Text(
                        comp['summary'] ?? '',
                        style: const TextStyle(fontSize: 11, color: Colors.white),
                      ),
                    ],
                  ),
                ),
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                  decoration: BoxDecoration(
                    color: const Color(0xFF070B14),
                    borderRadius: BorderRadius.circular(6),
                  ),
                  child: Text(
                    '${(comp['confidence_delta_percentage'] as num) >= 0 ? '+' : ''}${(comp['confidence_delta_percentage'] as num).toStringAsFixed(1)}%',
                    style: TextStyle(
                      fontSize: 11,
                      fontWeight: FontWeight.bold,
                      fontFamily: 'monospace',
                      color: comp['status'] == 'improved' ? Colors.greenAccent : Colors.amberAccent,
                    ),
                  ),
                ),
              ],
            ),
          ),

        // View 1 & 2: Side-by-Side Images
        Row(
          children: [
            Expanded(
              child: Container(
                padding: const EdgeInsets.all(10),
                decoration: BoxDecoration(
                  color: const Color(0xFF070B14),
                  borderRadius: BorderRadius.circular(14),
                  border: Border.all(color: const Color(0xFF1A263D)),
                ),
                child: Column(
                  children: [
                    const Text('1. ORIGINAL IMAGE', style: TextStyle(fontSize: 10, fontWeight: FontWeight.bold, color: Colors.white60, letterSpacing: 0.8)),
                    const SizedBox(height: 8),
                    Container(
                      height: 120,
                      decoration: BoxDecoration(
                        color: const Color(0xFF070B14),
                        borderRadius: BorderRadius.circular(8),
                      ),
                      child: Image.memory(base64Decode(origB64), fit: BoxFit.contain),
                    ),
                    const SizedBox(height: 6),
                    const Text('Source Preserved', style: TextStyle(fontSize: 10, color: Colors.white38)),
                  ],
                ),
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: Container(
                padding: const EdgeInsets.all(10),
                decoration: BoxDecoration(
                  color: const Color(0xFF070B14),
                  borderRadius: BorderRadius.circular(14),
                  border: Border.all(color: Color(0xFF007DFE).withValues(alpha: 0.5)),
                ),
                child: Column(
                  children: [
                    const Text('2. AI-RESTORED IMAGE', style: TextStyle(fontSize: 10, fontWeight: FontWeight.bold, color: Color(0xFF38BDF8), letterSpacing: 0.8)),
                    const SizedBox(height: 8),
                    Container(
                      height: 120,
                      decoration: BoxDecoration(
                        color: const Color(0xFF070B14),
                        borderRadius: BorderRadius.circular(8),
                      ),
                      child: enhB64 != null ? Image.memory(base64Decode(enhB64), fit: BoxFit.contain) : const SizedBox(),
                    ),
                    const SizedBox(height: 6),
                    const Text('AI Restorer + CLAHE', style: TextStyle(fontSize: 10, color: Color(0xFF38BDF8))),
                  ],
                ),
              ),
            ),
          ],
        ),
        const SizedBox(height: 14),

        // View 3: Quality Assessment (Before vs After)
        Container(
          padding: const EdgeInsets.all(14),
          decoration: BoxDecoration(
            color: const Color(0xFF0E1626),
            borderRadius: BorderRadius.circular(14),
            border: Border.all(color: const Color(0xFF1A263D)),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  const Text('3. IMAGE QUALITY ASSESSMENT & DELTAS', style: TextStyle(fontSize: 11, fontWeight: FontWeight.bold, color: Colors.white38, letterSpacing: 0.8)),
                  Row(
                    children: [
                      Text(
                        'Orig: ${quality['readability_score']}',
                        style: const TextStyle(fontSize: 11, fontWeight: FontWeight.bold, color: Colors.white70, fontFamily: 'monospace'),
                      ),
                      if (data['enhanced_image_quality'] != null) ...[
                        const Text(' → ', style: TextStyle(color: Colors.white38, fontSize: 11)),
                        Text(
                          '${data['enhanced_image_quality']['readability_score']}/100',
                          style: const TextStyle(fontSize: 11, fontWeight: FontWeight.bold, color: Colors.greenAccent, fontFamily: 'monospace'),
                        ),
                      ],
                    ],
                  ),
                ],
              ),
              const SizedBox(height: 10),
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  _qualityItem('Blur Var', '${metrics['blur_laplacian_variance']}',
                    data['enhanced_image_quality'] != null ? '${data['enhanced_image_quality']['metrics']['blur_laplacian_variance']}' : null),
                  _qualityItem('Noise (σ)', '${metrics['noise_sigma']}',
                    data['enhanced_image_quality'] != null ? '${data['enhanced_image_quality']['metrics']['noise_sigma']}' : null),
                  _qualityItem('Brightness', '${metrics['brightness_mean']}',
                    data['enhanced_image_quality'] != null ? '${data['enhanced_image_quality']['metrics']['brightness_mean']}' : null),
                  _qualityItem('Contrast', '${metrics['contrast_std']}',
                    data['enhanced_image_quality'] != null ? '${data['enhanced_image_quality']['metrics']['contrast_std']}' : null),
                ],
              ),
            ],
          ),
        ),
        const SizedBox(height: 14),

        // View 4: Dual Predictions Comparison
        if (origPred != null)
          Container(
            padding: const EdgeInsets.all(14),
            decoration: BoxDecoration(
              color: const Color(0xFF0E1626),
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: const Color(0xFF1A263D)),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text('4. DUAL GTSRB RECOGNITION COMPARISON', style: TextStyle(fontSize: 11, fontWeight: FontWeight.bold, color: Color(0xFF64748B), letterSpacing: 0.8)),
                const SizedBox(height: 10),

                // Original Prediction
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Row(
                            children: [
                              const Text('Original Image Prediction:', style: TextStyle(fontSize: 10, color: Colors.white54)),
                              if (origPred['inference_time_ms'] != null)
                                Text(' (${(origPred['inference_time_ms'] as num).toStringAsFixed(0)} ms)', style: const TextStyle(fontSize: 10, color: Colors.white38, fontFamily: 'monospace')),
                            ],
                          ),
                          Text(origPred['class_name'], style: const TextStyle(fontSize: 13, fontWeight: FontWeight.bold, color: Colors.white)),
                          Text('Class #${origPred['class_id']} • ${origPred['category'] ?? 'General'}', style: const TextStyle(fontSize: 10, color: Colors.white38)),
                        ],
                      ),
                    ),
                    Text(
                      '${((origPred['confidence'] as num) * 100).toStringAsFixed(1)}%',
                      style: const TextStyle(fontSize: 14, fontWeight: FontWeight.bold, color: Colors.greenAccent, fontFamily: 'monospace'),
                    ),
                  ],
                ),

                if (enhPred != null) ...[
                  const Divider(color: Color(0xFF1A263D), height: 16),
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              children: [
                                const Text('AI-Restored Image Prediction:', style: TextStyle(fontSize: 10, color: Color(0xFF38BDF8))),
                                if (enhPred['inference_time_ms'] != null)
                                  Text(' (${(enhPred['inference_time_ms'] as num).toStringAsFixed(0)} ms)', style: const TextStyle(fontSize: 10, color: Colors.white38, fontFamily: 'monospace')),
                              ],
                            ),
                            Text(enhPred['class_name'], style: const TextStyle(fontSize: 13, fontWeight: FontWeight.bold, color: Colors.white)),
                            Text('Class #${enhPred['class_id']} • ${enhPred['category'] ?? 'General'}', style: const TextStyle(fontSize: 10, color: Colors.white38)),
                          ],
                        ),
                      ),
                      Text(
                        '${((enhPred['confidence'] as num) * 100).toStringAsFixed(1)}%',
                        style: const TextStyle(fontSize: 14, fontWeight: FontWeight.bold, color: Color(0xFF38BDF8), fontFamily: 'monospace'),
                      ),
                    ],
                  ),
                ],

                // Top-5 Breakdown for Original
                const SizedBox(height: 12),
                const Text('Top-5 Softmax Distribution (Original):', style: TextStyle(fontSize: 10, color: Colors.white38)),
                const SizedBox(height: 4),
                ...(origPred['top5'] as List).take(5).map((item) {
                  final pct = (item['percentage'] as num).toDouble();
                  return Padding(
                    padding: const EdgeInsets.symmetric(vertical: 2.0),
                    child: Row(
                      children: [
                        Expanded(
                          flex: 3,
                          child: Text(item['class_name'], style: const TextStyle(color: Colors.white70, fontSize: 10), overflow: TextOverflow.ellipsis),
                        ),
                        Expanded(
                          flex: 2,
                          child: LinearProgressIndicator(
                            value: pct / 100,
                            backgroundColor: const Color(0xFF070B14),
                            valueColor: const AlwaysStoppedAnimation<Color>(Colors.white38),
                            minHeight: 3,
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
      ],
    );
  }

  Widget _qualityItem(String label, String value, [String? enhancedValue]) {
    return Column(
      children: [
        Text(label, style: const TextStyle(fontSize: 10, color: Color(0xFF64748B))),
        const SizedBox(height: 2),
        Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(value, style: const TextStyle(fontSize: 11, fontWeight: FontWeight.bold, color: Colors.white70, fontFamily: 'monospace')),
            if (enhancedValue != null) ...[
              const Text('→', style: TextStyle(fontSize: 10, color: Colors.white38)),
              Text(enhancedValue, style: const TextStyle(fontSize: 11, fontWeight: FontWeight.bold, color: Color(0xFF38BDF8), fontFamily: 'monospace')),
            ],
          ],
        ),
      ],
    );
  }
}
