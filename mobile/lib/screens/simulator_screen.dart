import 'dart:convert';
import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'package:provider/provider.dart';
import '../services/api_service.dart';

class SimulatorScreen extends StatefulWidget {
  const SimulatorScreen({super.key});

  @override
  State<SimulatorScreen> createState() => _SimulatorScreenState();
}

class _SimulatorScreenState extends State<SimulatorScreen> {
  String _selectedPreset = 'heavy_rain';
  double _rain = 0.85;
  double _fog = 0.35;
  double _glare = 0.1;
  double _motionBlur = 0.25;
  double _brightness = -25.0;
  double _contrast = 0.75;
  double _noise = 0.4;

  int _selectedClassId = 14; // Stop sign
  bool _loading = false;
  Map<String, dynamic>? _result;
  String? _error;

  void _applyPreset(String id) {
    setState(() {
      _selectedPreset = id;
      if (id == 'clear') {
        _rain = 0.0; _fog = 0.0; _glare = 0.0; _motionBlur = 0.0; _brightness = 0.0; _contrast = 1.0; _noise = 0.0;
      } else if (id == 'heavy_rain') {
        _rain = 0.85; _fog = 0.35; _glare = 0.1; _motionBlur = 0.25; _brightness = -25.0; _contrast = 0.75; _noise = 0.4;
      } else if (id == 'dense_fog') {
        _rain = 0.0; _fog = 0.85; _glare = 0.15; _motionBlur = 0.1; _brightness = 15.0; _contrast = 0.45; _noise = 0.2;
      } else if (id == 'night_low_light') {
        _rain = 0.0; _fog = 0.1; _glare = 0.0; _motionBlur = 0.35; _brightness = -80.0; _contrast = 0.65; _noise = 0.65;
      } else if (id == 'headlight_glare') {
        _rain = 0.0; _fog = 0.15; _glare = 0.9; _motionBlur = 0.15; _brightness = 35.0; _contrast = 1.3; _noise = 0.2;
      } else if (id == 'motion_blur') {
        _rain = 0.0; _fog = 0.0; _glare = 0.0; _motionBlur = 0.85; _brightness = 0.0; _contrast = 0.9; _noise = 0.1;
      }
    });
  }

  Future<void> _runSimulation() async {
    setState(() {
      _loading = true;
      _error = null;
    });

    final api = Provider.of<ApiService>(context, listen: false);

    try {
      // Fetch reference sign sample from dataset
      final sampleUri = Uri.parse('${api.baseUrl}/dataset/val_clear/cls_$_selectedClassId.jpg');
      final resp = await http.get(sampleUri);
      Uint8List imageBytes;
      if (resp.statusCode == 200) {
        imageBytes = resp.bodyBytes;
      } else {
        throw Exception('Backend returned status ${resp.statusCode} fetching sign image');
      }

      final simRes = await api.simulateDrift(
        imageBase64: base64Encode(imageBytes),
        preset: _selectedPreset,
        rain: _rain,
        fog: _fog,
        glare: _glare,
        motionBlur: _motionBlur,
        brightness: _brightness,
        contrast: _contrast,
        noise: _noise,
      );
      if (mounted) setState(() => _result = simRes);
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
        title: const Text('Environmental Drift Simulator', style: TextStyle(fontSize: 16, color: Colors.white)),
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
            // Sign Selection
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
              decoration: BoxDecoration(
                color: const Color(0xFF0E1626),
                borderRadius: BorderRadius.circular(14),
                border: Border.all(color: const Color(0xFF1A263D)),
              ),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  const Text('SIGN TO SIMULATE', style: TextStyle(fontSize: 11, fontWeight: FontWeight.bold, color: Colors.white38, letterSpacing: 1.1)),
                  DropdownButton<int>(
                    value: _selectedClassId,
                    dropdownColor: const Color(0xFF0E1626),
                    style: const TextStyle(fontSize: 12, color: Colors.white),
                    underline: const SizedBox(),
                    onChanged: (val) {
                      if (val != null) setState(() => _selectedClassId = val);
                    },
                    items: const [
                      DropdownMenuItem(value: 14, child: Text('Class #14: Stop Sign')),
                      DropdownMenuItem(value: 1, child: Text('Class #1: Speed Limit 30')),
                      DropdownMenuItem(value: 17, child: Text('Class #17: No Entry')),
                      DropdownMenuItem(value: 33, child: Text('Class #33: Turn Right Ahead')),
                      DropdownMenuItem(value: 13, child: Text('Class #13: Yield')),
                    ],
                  ),
                ],
              ),
            ),
            const SizedBox(height: 16),

            // Presets row
            const Text('ATMOSPHERIC PRESETS', style: TextStyle(fontSize: 11, fontWeight: FontWeight.bold, color: Colors.white38, letterSpacing: 1.1)),
            const SizedBox(height: 8),

            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                _presetChip('clear', 'Clear Sky'),
                _presetChip('heavy_rain', 'Heavy Rain'),
                _presetChip('dense_fog', 'Dense Fog'),
                _presetChip('night_low_light', 'Night / Dark'),
                _presetChip('headlight_glare', 'Glare'),
                _presetChip('motion_blur', 'Motion Blur'),
              ],
            ),
            const SizedBox(height: 16),

            // Sliders Container
            Container(
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: const Color(0xFF0E1626),
                borderRadius: BorderRadius.circular(16),
                border: Border.all(color: const Color(0xFF1A263D)),
              ),
              child: Column(
                children: [
                  _sliderRow('Rain', _rain, 0.0, 1.0, (v) => setState(() => _rain = v)),
                  _sliderRow('Fog', _fog, 0.0, 1.0, (v) => setState(() => _fog = v)),
                  _sliderRow('Motion Blur', _motionBlur, 0.0, 1.0, (v) => setState(() => _motionBlur = v)),
                  _sliderRow('Glare', _glare, 0.0, 1.0, (v) => setState(() => _glare = v)),
                  _sliderRow('Noise', _noise, 0.0, 1.0, (v) => setState(() => _noise = v)),
                ],
              ),
            ),
            const SizedBox(height: 16),

            ElevatedButton.icon(
              onPressed: _loading ? null : _runSimulation,
              icon: _loading
                  ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(color: Colors.white, strokeWidth: 2))
                  : const Icon(Icons.tune, size: 18),
              label: Text(_loading ? 'Simulating Physics & Evaluating Drift...' : 'Run Environmental Simulation'),
              style: ElevatedButton.styleFrom(
                backgroundColor: const Color(0xFF007DFE),
                foregroundColor: Colors.white,
                padding: const EdgeInsets.symmetric(vertical: 14),
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
              ),
            ),
            const SizedBox(height: 16),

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

            if (_result != null) ...[
              _buildSimulationOutcome(_result!),
            ],
          ],
        ),
      ),
    );
  }

  Widget _presetChip(String id, String label) {
    final isSelected = _selectedPreset == id;
    return ChoiceChip(
      label: Text(label, style: TextStyle(fontSize: 11, color: isSelected ? Colors.white : Colors.white70)),
      selected: isSelected,
      onSelected: (_) => _applyPreset(id),
      selectedColor: const Color(0xFF007DFE),
      backgroundColor: const Color(0xFF0E1626),
      side: BorderSide(color: isSelected ? const Color(0xFF007DFE) : const Color(0xFF1A263D)),
    );
  }

  Widget _sliderRow(String label, double val, double min, double max, ValueChanged<double> onChanged) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 2.0),
      child: Row(
        children: [
          SizedBox(
            width: 80,
            child: Text(label, style: const TextStyle(fontSize: 11, color: Colors.white70)),
          ),
          Expanded(
            child: Slider(
              value: val,
              min: min,
              max: max,
              onChanged: onChanged,
              activeColor: const Color(0xFF007DFE),
              inactiveColor: const Color(0xFF070B14),
            ),
          ),
          SizedBox(
            width: 40,
            child: Text('${(val * 100).toInt()}%', style: const TextStyle(fontSize: 11, color: Colors.white54, fontFamily: 'monospace')),
          ),
        ],
      ),
    );
  }

  Widget _buildSimulationOutcome(Map<String, dynamic> data) {
    final impact = data['degradation_impact'];
    return Container(
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: const Color(0xFF0E1626),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: const Color(0xFF1A263D)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text('SIMULATION DRIFT IMPACT', style: TextStyle(fontSize: 11, fontWeight: FontWeight.bold, color: Colors.white38, letterSpacing: 1.1)),
          const SizedBox(height: 12),
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              _impactMetric('Confidence Drop', '-${impact['confidence_drop_percentage']}%', Colors.redAccent),
              _impactMetric('Entropy Increase', '+${impact['entropy_increase_bits']} b', Colors.amberAccent),
              _impactMetric('L2 Feature Drift', '${impact['feature_l2_drift']}', const Color(0xFF38BDF8)),
            ],
          ),
        ],
      ),
    );
  }

  Widget _impactMetric(String label, String val, Color color) {
    return Column(
      children: [
        Text(label, style: const TextStyle(fontSize: 10, color: Colors.white54)),
        const SizedBox(height: 4),
        Text(val, style: TextStyle(fontSize: 14, fontWeight: FontWeight.bold, color: color, fontFamily: 'monospace')),
      ],
    );
  }
}
