import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import '../services/api_service.dart';
import '../services/offline_inference_service.dart';

class HomeDashboardScreen extends StatefulWidget {
  const HomeDashboardScreen({super.key});

  @override
  State<HomeDashboardScreen> createState() => _HomeDashboardScreenState();
}

class _HomeDashboardScreenState extends State<HomeDashboardScreen> {
  Map<String, dynamic>? _summary;
  Map<String, dynamic>? _health;
  int _unsyncedCount = 0;
  bool _loading = true;
  bool _syncing = false;

  @override
  void initState() {
    super.initState();
    _loadData();
  }

  Future<void> _loadData() async {
    setState(() => _loading = true);
    final api = Provider.of<ApiService>(context, listen: false);
    final offline = Provider.of<OfflineInferenceService>(context, listen: false);

    try {
      _unsyncedCount = await offline.getUnsyncedCount();
    } catch (_) {}

    try {
      final sum = await api.getAnalyticsSummary();
      if (mounted) setState(() => _summary = sum);
    } catch (_) {}
    try {
      final hlth = await api.getHealth();
      if (mounted) setState(() => _health = hlth);
    } catch (_) {}
    if (mounted) setState(() => _loading = false);
  }

  Future<void> _quickSync() async {
    final api = Provider.of<ApiService>(context, listen: false);
    final offline = Provider.of<OfflineInferenceService>(context, listen: false);

    setState(() => _syncing = true);
    try {
      final res = await offline.syncWithCloud(api.baseUrl);
      if (mounted) {
        if (res['status'] == 'SUCCESS') {
          ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(
              content: Text('Synced ${res['synced_count']} offline prediction(s) with cloud database!'),
              backgroundColor: Colors.green,
            ),
          );
        } else {
          ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(content: Text('Sync: ${res['status']}'), backgroundColor: Colors.orange),
          );
        }
      }
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Sync failed: $e'), backgroundColor: Colors.redAccent),
        );
      }
    } finally {
      if (mounted) {
        setState(() => _syncing = false);
        _loadData();
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final isOnline = _health != null && _health!['status'] == 'healthy';

    return Scaffold(
      backgroundColor: const Color(0xFF090D16),
      appBar: AppBar(
        backgroundColor: const Color(0xFF0F172A),
        elevation: 0,
        bottom: _loading
            ? const PreferredSize(
                preferredSize: Size.fromHeight(2),
                child: LinearProgressIndicator(
                  minHeight: 2,
                  color: Color(0xFF0C8EE9),
                  backgroundColor: Colors.transparent,
                ),
              )
            : null,
        title: const Text(
          'Traffic Sign AI',
          style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold, color: Colors.white),
        ),
        actions: [
          // Connection Status Pill
          Padding(
            padding: const EdgeInsets.only(right: 8.0),
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
              decoration: BoxDecoration(
                color: isOnline
                    ? Colors.green.withValues(alpha: 0.15)
                    : Colors.orange.withValues(alpha: 0.15),
                borderRadius: BorderRadius.circular(12),
                border: Border.all(
                  color: isOnline
                      ? Colors.greenAccent.withValues(alpha: 0.4)
                      : Colors.orangeAccent.withValues(alpha: 0.4),
                  width: 0.5,
                ),
              ),
              child: Row(
                children: [
                  Container(
                    width: 7,
                    height: 7,
                    decoration: BoxDecoration(
                      color: isOnline ? Colors.greenAccent : Colors.orangeAccent,
                      shape: BoxShape.circle,
                    ),
                  ),
                  const SizedBox(width: 5),
                  Text(
                    isOnline ? 'Online (Cloud)' : 'Offline (ONNX)',
                    style: TextStyle(
                      fontSize: 10,
                      fontWeight: FontWeight.bold,
                      color: isOnline ? Colors.greenAccent : Colors.orangeAccent,
                      fontFamily: 'monospace',
                    ),
                  ),
                ],
              ),
            ),
          ),
          IconButton(
            icon: const Icon(Icons.refresh, color: Colors.white70, size: 20),
            onPressed: _loadData,
          ),
        ],
      ),
      body: RefreshIndicator(
        onRefresh: _loadData,
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(16.0),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              // Hero Action Banner
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(20),
                decoration: BoxDecoration(
                  gradient: const LinearGradient(
                    colors: [Color(0xFF0C8EE9), Color(0xFF0259A1)],
                    begin: Alignment.topLeft,
                    end: Alignment.bottomRight,
                  ),
                  borderRadius: BorderRadius.circular(20),
                  boxShadow: [
                    BoxShadow(
                      color: const Color(0xFF0C8EE9).withValues(alpha: 0.25),
                      blurRadius: 16,
                      offset: const Offset(0, 6),
                    ),
                  ],
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Deep Learning Traffic Sign AI',
                      style: TextStyle(
                        fontSize: 18,
                        fontWeight: FontWeight.bold,
                        color: Colors.white,
                      ),
                    ),
                    const SizedBox(height: 6),
                    const Text(
                      '43-Class GTSRB classification with environmental drift adaptation and 4-view image enhancement.',
                      style: TextStyle(fontSize: 12, color: Colors.white70, height: 1.4),
                    ),
                    const SizedBox(height: 16),
                    Row(
                      children: [
                        ElevatedButton.icon(
                          onPressed: () => Navigator.pushNamed(context, '/camera'),
                          icon: const Icon(Icons.camera_alt, size: 16),
                          label: const Text('Capture Sign', style: TextStyle(fontSize: 12)),
                          style: ElevatedButton.styleFrom(
                            backgroundColor: Colors.white,
                            foregroundColor: const Color(0xFF074C84),
                            elevation: 0,
                            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                          ),
                        ),
                        const SizedBox(width: 10),
                        OutlinedButton.icon(
                          onPressed: () => Navigator.pushNamed(context, '/simulator'),
                          icon: const Icon(Icons.tune, size: 16, color: Colors.white),
                          label: const Text('Simulator', style: TextStyle(fontSize: 12, color: Colors.white)),
                          style: OutlinedButton.styleFrom(
                            side: const BorderSide(color: Colors.white60),
                            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                          ),
                        ),
                        const SizedBox(width: 10),
                        OutlinedButton.icon(
                          onPressed: () => Navigator.pushNamed(context, '/live_camera'),
                          icon: const Icon(Icons.videocam, size: 16, color: Colors.cyanAccent),
                          label: const Text('Live Camera', style: TextStyle(fontSize: 12, color: Colors.cyanAccent)),
                          style: OutlinedButton.styleFrom(
                            side: const BorderSide(color: Colors.cyanAccent),
                            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                          ),
                        ),
                      ],
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 16),

              // Pending Offline Sync Banner
              if (_unsyncedCount > 0)
                Container(
                  width: double.infinity,
                  padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
                  margin: const EdgeInsets.only(bottom: 16),
                  decoration: BoxDecoration(
                    color: const Color(0xFF1E293B),
                    borderRadius: BorderRadius.circular(14),
                    border: Border.all(color: Colors.orangeAccent.withValues(alpha: 0.5)),
                  ),
                  child: Row(
                    children: [
                      const Icon(Icons.cloud_upload_outlined, color: Colors.orangeAccent, size: 22),
                      const SizedBox(width: 10),
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              '$_unsyncedCount Offline Prediction(s) Pending Sync',
                              style: const TextStyle(color: Colors.white, fontSize: 12, fontWeight: FontWeight.bold),
                            ),
                            const Text(
                              'Recorded on-device with ONNX runtime.',
                              style: TextStyle(color: Colors.white54, fontSize: 10),
                            ),
                          ],
                        ),
                      ),
                      ElevatedButton(
                        onPressed: _syncing ? null : _quickSync,
                        style: ElevatedButton.styleFrom(
                          backgroundColor: Colors.orangeAccent,
                          foregroundColor: Colors.black,
                          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                          minimumSize: const Size(60, 32),
                          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
                        ),
                        child: _syncing
                            ? const SizedBox(width: 14, height: 14, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.black))
                            : const Text('Sync', style: TextStyle(fontSize: 11, fontWeight: FontWeight.bold)),
                      ),
                    ],
                  ),
                ),

              // KPI Grid
              const Text(
                'SYSTEM TELEMETRY',
                style: TextStyle(
                  fontSize: 11,
                  fontWeight: FontWeight.bold,
                  letterSpacing: 1.2,
                  color: Colors.white38,
                  fontFamily: 'monospace',
                ),
              ),
              const SizedBox(height: 10),

              GridView.count(
                crossAxisCount: 2,
                crossAxisSpacing: 12,
                mainAxisSpacing: 12,
                shrinkWrap: true,
                physics: const NeverScrollableScrollPhysics(),
                childAspectRatio: 1.5,
                children: [
                  _buildKpiCard(
                    'Processed Signs',
                    '${_summary?['total_images_processed'] ?? 0}',
                    'Inference Events',
                    Icons.image,
                    const Color(0xFF38BDF8),
                  ),
                  _buildKpiCard(
                    'Avg Confidence',
                    '${_summary?['avg_confidence_pct'] ?? 92.4}%',
                    'Softmax Margin',
                    Icons.verified,
                    Colors.greenAccent,
                  ),
                  _buildKpiCard(
                    'Drift Events',
                    '${_summary?['drift_events_detected'] ?? 0}',
                    'KS-FDR / MMD',
                    Icons.trending_down,
                    Colors.amberAccent,
                  ),
                  _buildKpiCard(
                    'Active Model',
                    _health?['active_model_version'] ?? 'v1.0.0',
                    'PyTorch 43 Cls',
                    Icons.memory,
                    const Color(0xFFA78BFA),
                  ),
                ],
              ),
              const SizedBox(height: 24),

              // Quick Access Grid
              const Text(
                'OPERATIONS & MODULES',
                style: TextStyle(
                  fontSize: 11,
                  fontWeight: FontWeight.bold,
                  letterSpacing: 1.2,
                  color: Colors.white38,
                  fontFamily: 'monospace',
                ),
              ),
              const SizedBox(height: 10),

              _buildNavListTile(
                icon: Icons.camera_enhance,
                title: 'Live Camera & Gallery Recognition',
                subtitle: 'Capture traffic sign with phone camera or upload photo',
                route: '/camera',
              ),
              _buildNavListTile(
                icon: Icons.videocam,
                title: 'Live Camera Detection',
                subtitle: 'Real-time streaming with multi-sign detection & TTS voice',
                route: '/live_camera',
              ),
              _buildNavListTile(
                icon: Icons.auto_awesome,
                title: 'Image Enhancement Pipeline',
                subtitle: '4-view inspection: Denoising, CLAHE, and Deblurring',
                route: '/enhancement',
              ),
              _buildNavListTile(
                icon: Icons.water_drop,
                title: 'Environmental Drift Simulator',
                subtitle: 'Rain, fog, glare, and vehicle motion blur stress tests',
                route: '/simulator',
              ),
              _buildNavListTile(
                icon: Icons.show_chart,
                title: 'Statistical Drift Status',
                subtitle: 'Kolmogorov-Smirnov test and RKHS Maximum Mean Discrepancy',
                route: '/drift',
              ),
              _buildNavListTile(
                icon: Icons.wb_sunny,
                title: 'Weather & Atmosphere Telemetry',
                subtitle: 'Open-Meteo external data paired with camera analysis',
                route: '/weather',
              ),
              _buildNavListTile(
                icon: Icons.history,
                title: 'Prediction Audit History',
                subtitle: 'Detailed classification logs, entropy, and latency',
                route: '/history',
              ),
              _buildNavListTile(
                icon: Icons.settings,
                title: 'Settings & Connection Test',
                subtitle: 'Backend URL, live ping test, and operator credentials',
                route: '/settings',
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildKpiCard(String label, String value, String sub, IconData icon, Color color) {
    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: const Color(0xFF131B2E),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: const Color(0xFF1E293B)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(label, style: const TextStyle(fontSize: 11, color: Colors.white60)),
              Icon(icon, color: color, size: 16),
            ],
          ),
          Text(
            value,
            style: TextStyle(
              fontSize: 18,
              fontWeight: FontWeight.bold,
              color: color,
              fontFamily: 'monospace',
            ),
          ),
          Text(sub, style: const TextStyle(fontSize: 10, color: Colors.white38)),
        ],
      ),
    );
  }

  Widget _buildNavListTile({
    required IconData icon,
    required String title,
    required String subtitle,
    required String route,
  }) {
    return Container(
      margin: const EdgeInsets.only(bottom: 8),
      decoration: BoxDecoration(
        color: const Color(0xFF131B2E),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: const Color(0xFF1E293B)),
      ),
      child: ListTile(
        leading: Container(
          width: 40,
          height: 40,
          decoration: BoxDecoration(
            color: const Color(0xFF090D16),
            borderRadius: BorderRadius.circular(10),
          ),
          child: Icon(icon, color: const Color(0xFF0C8EE9), size: 20),
        ),
        title: Text(title, style: const TextStyle(fontSize: 13, fontWeight: FontWeight.bold, color: Colors.white)),
        subtitle: Text(subtitle, style: const TextStyle(fontSize: 11, color: Colors.white60)),
        trailing: const Icon(Icons.chevron_right, color: Colors.white38, size: 18),
        onTap: () => Navigator.pushNamed(context, route),
      ),
    );
  }
}
