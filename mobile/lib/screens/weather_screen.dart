import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import '../services/api_service.dart';

class WeatherScreen extends StatefulWidget {
  const WeatherScreen({super.key});

  @override
  State<WeatherScreen> createState() => _WeatherScreenState();
}

class _WeatherScreenState extends State<WeatherScreen> {
  Map<String, dynamic>? _data;
  bool _loading = true;
  bool _isOffline = false;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    setState(() => _loading = true);
    final api = Provider.of<ApiService>(context, listen: false);

    if (api.forceOffline) {
      if (mounted) {
        setState(() {
          _isOffline = true;
          _loading = false;
        });
      }
      return;
    }

    try {
      final res = await api.getWeather();
      if (mounted) {
        setState(() {
          _data = res;
          _isOffline = false;
        });
      }
    } catch (_) {
      if (mounted) {
        setState(() {
          _isOffline = true;
        });
      }
    }
    if (mounted) setState(() => _loading = false);
  }

  @override
  Widget build(BuildContext context) {
    final ext = _data?['external_weather']?['conditions'];
    final cam = _data?['camera_environmental_analysis'];

    return Scaffold(
      backgroundColor: const Color(0xFF070B14),
      appBar: AppBar(
        backgroundColor: const Color(0xFF0A101D),
        title: const Text('Weather & Atmospheric Telemetry', style: TextStyle(fontSize: 16, color: Colors.white, fontWeight: FontWeight.bold)),
        actions: [
          IconButton(icon: const Icon(Icons.refresh, color: Colors.white70), onPressed: _load),
        ],
        bottom: PreferredSize(
          preferredSize: const Size.fromHeight(1),
          child: Container(height: 1, color: const Color(0xFF1A263D)),
        ),
      ),
      body: _loading
          ? const Center(child: CircularProgressIndicator(color: Color(0xFF007DFE)))
          : SingleChildScrollView(
              padding: const EdgeInsets.all(16.0),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  // Offline indicator banner when weather information is unavailable
                  if (_isOffline || _data == null)
                    Container(
                      padding: const EdgeInsets.all(14),
                      margin: const EdgeInsets.only(bottom: 16),
                      decoration: BoxDecoration(
                        color: const Color(0xFF0E1626),
                        borderRadius: BorderRadius.circular(14),
                        border: Border(
                          left: const BorderSide(color: Color(0xFFF59E0B), width: 3),
                          top: BorderSide(color: Colors.orange.withValues(alpha: 0.2)),
                          right: BorderSide(color: Colors.orange.withValues(alpha: 0.2)),
                          bottom: BorderSide(color: Colors.orange.withValues(alpha: 0.2)),
                        ),
                      ),
                      child: const Row(
                        children: [
                          Icon(Icons.cloud_off, color: Colors.orangeAccent, size: 24),
                          SizedBox(width: 12),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  'Weather Telemetry Unavailable Offline',
                                  style: TextStyle(color: Colors.orangeAccent, fontSize: 13, fontWeight: FontWeight.bold),
                                ),
                                SizedBox(height: 4),
                                Text(
                                  'Atmospheric conditions (Open-Meteo API) require an active internet connection. On-device traffic sign recognition continues to work offline.',
                                  style: TextStyle(color: Colors.white70, fontSize: 11),
                                ),
                              ],
                            ),
                          ),
                        ],
                      ),
                    ),

                  // Source A: Open-Meteo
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
                        Row(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,
                          children: [
                            const Text('SOURCE A: METEOROLOGICAL API', style: TextStyle(fontSize: 10, fontWeight: FontWeight.bold, color: Colors.white38, letterSpacing: 1.1)),
                            Text(
                              _isOffline ? 'OFFLINE' : (_data?['external_weather']?['status'] ?? 'ONLINE'),
                              style: TextStyle(
                                fontSize: 10,
                                color: _isOffline ? Colors.orangeAccent : Colors.greenAccent,
                                fontWeight: FontWeight.bold,
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 12),
                        Text(
                          _isOffline ? '—' : '${ext?['temperature_c'] ?? 18}°C',
                          style: const TextStyle(fontSize: 36, fontWeight: FontWeight.bold, color: Colors.white),
                        ),
                        Text(
                          _isOffline ? 'Weather telemetry offline' : (ext?['condition_name'] ?? 'Clear sky'),
                          style: TextStyle(
                            fontSize: 14,
                            color: _isOffline ? Colors.white38 : const Color(0xFF38BDF8),
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                        const SizedBox(height: 14),
                        Row(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,
                          children: [
                            _statColumn('Humidity', _isOffline ? 'N/A' : '${ext?['relative_humidity_pct'] ?? 60}%'),
                            _statColumn('Precipitation', _isOffline ? 'N/A' : '${ext?['precipitation_mm'] ?? 0} mm'),
                            _statColumn('Visibility', _isOffline ? 'N/A' : '${ext?['visibility_km'] ?? 10} km'),
                          ],
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 16),

                  // Source B: Camera Environmental Analysis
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
                        const Text('SOURCE B: CAMERA ENVIRONMENTAL ANALYSIS', style: TextStyle(fontSize: 10, fontWeight: FontWeight.bold, color: Colors.white38, letterSpacing: 1.1)),
                        const SizedBox(height: 14),
                        Row(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,
                          children: [
                            _statColumn('Readability', '${cam?['avg_readability'] ?? 85}/100'),
                            _statColumn('Blur Var', '${cam?['avg_blur'] ?? 180}'),
                            _statColumn('Dark Ch Haze', '${cam?['avg_fog'] ?? 15}'),
                            _statColumn('Luminance', '${cam?['avg_brightness'] ?? 128}'),
                          ],
                        ),
                        const SizedBox(height: 12),
                        Text(
                          'Aggregated across ${cam?['frames_analyzed'] ?? 0} live camera frames.',
                          style: const TextStyle(fontSize: 10, color: Colors.white38),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
    );
  }

  Widget _statColumn(String label, String value) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(label, style: const TextStyle(fontSize: 10, color: Color(0xFF64748B))),
        const SizedBox(height: 2),
        Text(value, style: const TextStyle(fontSize: 13, fontWeight: FontWeight.bold, color: Colors.white, fontFamily: 'monospace')),
      ],
    );
  }
}
