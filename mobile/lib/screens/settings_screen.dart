import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import '../services/api_service.dart';

class SettingsScreen extends StatefulWidget {
  const SettingsScreen({super.key});

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  late TextEditingController _urlController;
  bool _testing = false;
  Map<String, dynamic>? _testResult;
  String? _testError;
  bool _saved = false;

  @override
  void initState() {
    super.initState();
    final api = Provider.of<ApiService>(context, listen: false);
    _urlController = TextEditingController(text: api.baseUrl);
    _runTest();
  }

  Future<void> _runTest() async {
    setState(() {
      _testing = true;
      _testError = null;
    });

    final api = Provider.of<ApiService>(context, listen: false);
    try {
      final res = await api.testAllConnections();
      if (mounted) setState(() => _testResult = res);
    } catch (e) {
      if (mounted) setState(() => _testError = e.toString().replaceAll('Exception: ', ''));
    } finally {
      if (mounted) setState(() => _testing = false);
    }
  }

  Future<void> _saveUrl() async {
    final api = Provider.of<ApiService>(context, listen: false);
    await api.setBaseUrl(_urlController.text.trim());
    setState(() => _saved = true);
    Future.delayed(const Duration(seconds: 2), () {
      if (mounted) setState(() => _saved = false);
    });
    _runTest();
  }

  @override
  Widget build(BuildContext context) {
    final comp = _testResult?['components'];

    return Scaffold(
      backgroundColor: const Color(0xFF070B14),
      appBar: AppBar(
        backgroundColor: const Color(0xFF0A101D),
        title: const Text('Settings & Diagnostics', style: TextStyle(fontSize: 16, color: Colors.white)),
        bottom: const PreferredSize(
          preferredSize: Size.fromHeight(1),
          child: Divider(height: 1, color: Color(0xFF1A263D)),
        ),
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Dedicated Connection Test Card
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
                      const Text(
                        'BACKEND CONNECTION AUDIT',
                        style: TextStyle(fontSize: 11, fontWeight: FontWeight.bold, color: Color(0xFF64748B), letterSpacing: 1.1),
                      ),
                      Text(
                        _testResult != null ? '${_testResult!['latency_ms']} ms' : '—',
                        style: const TextStyle(
                          fontSize: 11,
                          fontWeight: FontWeight.bold,
                          color: Color(0xFF10B981),
                          fontFamily: 'monospace',
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 12),

                  if (_testError != null) ...[
                    Container(
                      padding: const EdgeInsets.all(10),
                      margin: const EdgeInsets.only(bottom: 12),
                      decoration: BoxDecoration(
                        color: Colors.red.withValues(alpha: 0.15),
                        borderRadius: BorderRadius.circular(10),
                      ),
                      child: Text(_testError!, style: const TextStyle(color: Colors.redAccent, fontSize: 11)),
                    ),
                  ],

                  // Component Checks Grid
                  _checkRow('FastAPI Backend', comp?['backend']?['online'] == true),
                  _checkRow('SQLite / PostgreSQL Database', comp?['database']?['connected'] == true),
                  _checkRow('PyTorch TrafficSignCNN Model', comp?['model']?['loaded'] == true),
                  _checkRow('Weather Service API', comp?['weather_api']?['connected'] == true),
                  _checkRow('WebSocket Live Server', comp?['websocket']?['ready'] == true),

                  const SizedBox(height: 14),

                  SizedBox(
                    width: double.infinity,
                    child: ElevatedButton.icon(
                      onPressed: _testing ? null : _runTest,
                      icon: _testing
                          ? const SizedBox(width: 16, height: 16, child: CircularProgressIndicator(color: Colors.white, strokeWidth: 2))
                          : const Icon(Icons.refresh, size: 16),
                      label: Text(_testing ? 'Testing Live Connections...' : 'Test All Connections'),
                      style: ElevatedButton.styleFrom(
                        backgroundColor: const Color(0xFF007DFE),
                        foregroundColor: Colors.white,
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                      ),
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 20),

            // Server URL Configuration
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
                    'SERVER ENDPOINT URL',
                    style: TextStyle(fontSize: 11, fontWeight: FontWeight.bold, color: Color(0xFF64748B), letterSpacing: 1.1),
                  ),
                  const SizedBox(height: 10),
                  TextField(
                    controller: _urlController,
                    style: const TextStyle(color: Colors.white, fontSize: 13, fontFamily: 'monospace'),
                    decoration: InputDecoration(
                      filled: true,
                      fillColor: const Color(0xFF070B14),
                      focusedBorder: OutlineInputBorder(
                        borderRadius: BorderRadius.circular(10),
                        borderSide: const BorderSide(color: Color(0xFF007DFE), width: 1.5),
                      ),
                      enabledBorder: OutlineInputBorder(
                        borderRadius: BorderRadius.circular(10),
                        borderSide: const BorderSide(color: Color(0xFF1A263D)),
                      ),
                      border: OutlineInputBorder(
                        borderRadius: BorderRadius.circular(10),
                        borderSide: const BorderSide(color: Color(0xFF1A263D)),
                      ),
                      hintText: 'http://10.0.2.2:8000',
                      hintStyle: const TextStyle(color: Colors.white30),
                    ),
                  ),
                  const SizedBox(height: 6),
                  const Text(
                    'Use 10.0.2.2:8000 for standard Android Emulator, host LAN IP (192.168.x.x) for physical phone, or https:// URL for production server.',
                    style: TextStyle(fontSize: 10, color: Color(0xFF64748B), height: 1.4),
                  ),
                  const SizedBox(height: 12),
                  if (_saved) ...[
                    const Text('Saved and re-testing...', style: TextStyle(color: Color(0xFF10B981), fontSize: 11)),
                    const SizedBox(height: 8),
                  ],
                  SizedBox(
                    width: double.infinity,
                    child: ElevatedButton(
                      onPressed: _saveUrl,
                      style: ElevatedButton.styleFrom(
                        backgroundColor: const Color(0xFF007DFE),
                        foregroundColor: Colors.white,
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                      ),
                      child: const Text('Save & Apply Endpoint', style: TextStyle(fontSize: 12)),
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(height: 20),

            // Logout Button
            OutlinedButton.icon(
              onPressed: () {
                final api = Provider.of<ApiService>(context, listen: false);
                api.setToken(null);
                Navigator.pushReplacementNamed(context, '/login');
              },
              icon: const Icon(Icons.logout, size: 16, color: Colors.redAccent),
              label: const Text('Sign Out', style: TextStyle(color: Colors.redAccent, fontSize: 12)),
              style: OutlinedButton.styleFrom(
                side: const BorderSide(color: Colors.redAccent),
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                padding: const EdgeInsets.symmetric(vertical: 12),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _checkRow(String label, bool ok) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4.0),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Text(label, style: const TextStyle(fontSize: 12, color: Color(0xFF94A3B8))),
          Row(
            children: [
              Icon(
                ok ? Icons.check_circle : Icons.cancel,
                color: ok ? Colors.greenAccent : Colors.redAccent,
                size: 14,
              ),
              const SizedBox(width: 4),
              Text(
                ok ? 'OK' : 'FAIL',
                style: TextStyle(
                  fontSize: 11,
                  fontWeight: FontWeight.bold,
                  color: ok ? Colors.greenAccent : Colors.redAccent,
                  fontFamily: 'monospace',
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}
