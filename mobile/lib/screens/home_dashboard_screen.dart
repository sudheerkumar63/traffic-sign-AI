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
  int _currentBottomNavIndex = 0;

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
              content: Row(
                children: [
                  const Icon(Icons.check_circle_outline, color: Colors.greenAccent, size: 20),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      'Synced ${res['synced_count']} prediction(s) with cloud database.',
                      style: const TextStyle(fontWeight: FontWeight.w500),
                    ),
                  ),
                ],
              ),
              backgroundColor: const Color(0xFF0F1B2E),
            ),
          );
        } else {
          ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(
              content: Text('Sync note: ${res['status']}'),
              backgroundColor: const Color(0xFF0F1B2E),
            ),
          );
        }
      }
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Row(
              children: [
                const Icon(Icons.error_outline, color: Colors.redAccent, size: 20),
                const SizedBox(width: 10),
                Expanded(child: Text('Sync failed: $e')),
              ],
            ),
            backgroundColor: const Color(0xFF0F1B2E),
          ),
        );
      }
    } finally {
      if (mounted) {
        setState(() => _syncing = false);
        _loadData();
      }
    }
  }

  void _onBottomNavTapped(int index) {
    if (index == _currentBottomNavIndex) return;
    setState(() => _currentBottomNavIndex = index);
    switch (index) {
      case 0:
        // Already on home
        break;
      case 1:
        Navigator.pushNamed(context, '/live_camera');
        break;
      case 2:
        Navigator.pushNamed(context, '/camera');
        break;
      case 3:
        Navigator.pushNamed(context, '/history');
        break;
      case 4:
        Navigator.pushNamed(context, '/settings');
        break;
    }
  }

  @override
  Widget build(BuildContext context) {
    final isOnline = _health != null && _health!['status'] == 'healthy';

    return Scaffold(
      backgroundColor: const Color(0xFF070B14),
      appBar: _buildAppBar(isOnline),
      body: RefreshIndicator(
        color: const Color(0xFF007DFE),
        backgroundColor: const Color(0xFF0F172A),
        onRefresh: _loadData,
        child: SingleChildScrollView(
          physics: const AlwaysScrollableScrollPhysics(),
          padding: const EdgeInsets.symmetric(horizontal: 16.0, vertical: 12.0),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // 1. Welcome & Hero Overview Card
              _buildHeroWelcomeCard(isOnline),
              const SizedBox(height: 18),

              // 2. Pending Offline Sync Notification Card (if any)
              if (_unsyncedCount > 0) ...[
                _buildSyncBanner(),
                const SizedBox(height: 18),
              ],

              // 3. Quick Action Launch Matrix (No horizontal overflow)
              _buildActionMatrix(),
              const SizedBox(height: 24),

              // 4. Telemetry KPI Grid (Responsive, compact)
              _buildTelemetrySection(),
              const SizedBox(height: 24),

              // 5. Operations & Modules Cards
              _buildOperationsSection(),
              const SizedBox(height: 32),
            ],
          ),
        ),
      ),
      bottomNavigationBar: _buildBottomNavigationBar(),
    );
  }

  // --- Header / AppBar (Requirement 4) ---
  PreferredSizeWidget _buildAppBar(bool isOnline) {
    return AppBar(
      backgroundColor: const Color(0xFF0A101D),
      elevation: 0,
      scrolledUnderElevation: 0,
      titleSpacing: 16,
      bottom: _loading
          ? const PreferredSize(
              preferredSize: Size.fromHeight(2),
              child: LinearProgressIndicator(
                minHeight: 2,
                color: Color(0xFF007DFE),
                backgroundColor: Colors.transparent,
              ),
            )
          : null,
      title: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          // Compact App Logo
          Container(
            width: 32,
            height: 32,
            decoration: BoxDecoration(
              gradient: const LinearGradient(
                colors: [Color(0xFF007DFE), Color(0xFF00C6FF)],
                begin: Alignment.topLeft,
                end: Alignment.bottomRight,
              ),
              borderRadius: BorderRadius.circular(9),
              boxShadow: [
                BoxShadow(
                  color: const Color(0xFF007DFE).withValues(alpha: 0.35),
                  blurRadius: 8,
                  offset: const Offset(0, 2),
                ),
              ],
            ),
            child: const Center(
              child: Icon(Icons.traffic, color: Colors.white, size: 18),
            ),
          ),
          const SizedBox(width: 10),
          Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: const [
              Text(
                'Traffic Sign AI',
                style: TextStyle(
                  fontSize: 16,
                  fontWeight: FontWeight.w800,
                  color: Colors.white,
                  letterSpacing: 0.3,
                ),
              ),
              Text(
                'NEURAL VISION PLATFORM',
                style: TextStyle(
                  fontSize: 8.5,
                  fontWeight: FontWeight.w700,
                  letterSpacing: 1.2,
                  color: Color(0xFF38BDF8),
                  fontFamily: 'monospace',
                ),
              ),
            ],
          ),
        ],
      ),
      actions: [
        // Responsive Online/Offline Indicator Pill
        Padding(
          padding: const EdgeInsets.only(right: 6.0),
          child: Container(
            padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 5),
            decoration: BoxDecoration(
              color: isOnline
                  ? const Color(0xFF064E3B).withValues(alpha: 0.5)
                  : const Color(0xFF78350F).withValues(alpha: 0.5),
              borderRadius: BorderRadius.circular(20),
              border: Border.all(
                color: isOnline
                    ? const Color(0xFF10B981).withValues(alpha: 0.6)
                    : const Color(0xFFF59E0B).withValues(alpha: 0.6),
                width: 1,
              ),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Container(
                  width: 6.5,
                  height: 6.5,
                  decoration: BoxDecoration(
                    color: isOnline ? const Color(0xFF10B981) : const Color(0xFFF59E0B),
                    shape: BoxShape.circle,
                    boxShadow: [
                      BoxShadow(
                        color: isOnline
                            ? const Color(0xFF10B981).withValues(alpha: 0.6)
                            : const Color(0xFFF59E0B).withValues(alpha: 0.6),
                        blurRadius: 5,
                        spreadRadius: 1,
                      ),
                    ],
                  ),
                ),
                const SizedBox(width: 6),
                Text(
                  isOnline ? 'ONLINE' : 'OFFLINE',
                  style: TextStyle(
                    fontSize: 9.5,
                    fontWeight: FontWeight.w800,
                    letterSpacing: 0.5,
                    color: isOnline ? const Color(0xFF34D399) : const Color(0xFFFBBF24),
                    fontFamily: 'monospace',
                  ),
                ),
              ],
            ),
          ),
        ),
        IconButton(
          tooltip: 'Refresh Telemetry',
          icon: const Icon(Icons.refresh_rounded, color: Colors.white70, size: 20),
          onPressed: _loadData,
        ),
      ],
    );
  }

  // --- Hero Welcome Section (Requirements 1, 5) ---
  Widget _buildHeroWelcomeCard(bool isOnline) {
    return Container(
      width: double.infinity,
      decoration: BoxDecoration(
        gradient: const LinearGradient(
          colors: [
            Color(0xFF0F2042),
            Color(0xFF0A152E),
            Color(0xFF070E1E),
          ],
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
        ),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: const Color(0xFF1A335E), width: 1.2),
        boxShadow: [
          BoxShadow(
            color: const Color(0xFF007DFE).withValues(alpha: 0.12),
            blurRadius: 20,
            offset: const Offset(0, 8),
          ),
        ],
      ),
      child: Padding(
        padding: const EdgeInsets.all(18.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            // Engine Tag Badge
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3.5),
                  decoration: BoxDecoration(
                    color: const Color(0xFF007DFE).withValues(alpha: 0.18),
                    borderRadius: BorderRadius.circular(6),
                    border: Border.all(color: const Color(0xFF007DFE).withValues(alpha: 0.4)),
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: const [
                      Icon(Icons.bolt, color: Color(0xFF38BDF8), size: 12),
                      SizedBox(width: 4),
                      Text(
                        'DUAL-ENGINE GTSRB AI',
                        style: TextStyle(
                          color: Color(0xFF38BDF8),
                          fontSize: 9,
                          fontWeight: FontWeight.w700,
                          letterSpacing: 0.8,
                          fontFamily: 'monospace',
                        ),
                      ),
                    ],
                  ),
                ),
                Text(
                  isOnline ? 'Cloud Accelerated' : 'On-Device ONNX',
                  style: TextStyle(
                    fontSize: 10,
                    fontWeight: FontWeight.w600,
                    color: isOnline ? const Color(0xFF34D399) : const Color(0xFFFBBF24),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),
            const Text(
              'Autonomous Traffic Sign Recognition',
              style: TextStyle(
                fontSize: 18,
                fontWeight: FontWeight.w800,
                color: Colors.white,
                letterSpacing: -0.2,
              ),
            ),
            const SizedBox(height: 6),
            const Text(
              '43 standardized German sign classes with pre-classification validation, 4-view optical restoration, and environmental drift adaptation.',
              style: TextStyle(
                fontSize: 12,
                color: Color(0xFF94A3B8),
                height: 1.45,
              ),
            ),
          ],
        ),
      ),
    );
  }

  // --- Action Matrix: Capture, Live Camera, Simulator (Requirements 2, 6) ---
  Widget _buildActionMatrix() {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: const [
            Text(
              'PRIMARY RECOGNITION ACTIONS',
              style: TextStyle(
                fontSize: 10.5,
                fontWeight: FontWeight.w800,
                letterSpacing: 1.2,
                color: Color(0xFF64748B),
                fontFamily: 'monospace',
              ),
            ),
            Icon(Icons.touch_app_outlined, size: 13, color: Color(0xFF64748B)),
          ],
        ),
        const SizedBox(height: 10),
        // Primary Full-Width Action Card: Camera Recognition
        Material(
          color: Colors.transparent,
          child: InkWell(
            onTap: () => Navigator.pushNamed(context, '/camera'),
            borderRadius: BorderRadius.circular(16),
            child: Ink(
              decoration: BoxDecoration(
                gradient: const LinearGradient(
                  colors: [Color(0xFF0066CC), Color(0xFF004499)],
                  begin: Alignment.topLeft,
                  end: Alignment.bottomRight,
                ),
                borderRadius: BorderRadius.circular(16),
                border: Border.all(color: const Color(0xFF38BDF8).withValues(alpha: 0.5)),
                boxShadow: [
                  BoxShadow(
                    color: const Color(0xFF007DFE).withValues(alpha: 0.28),
                    blurRadius: 14,
                    offset: const Offset(0, 4),
                  ),
                ],
              ),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 16.0, vertical: 14.0),
                child: Row(
                  children: [
                    Container(
                      width: 44,
                      height: 44,
                      decoration: BoxDecoration(
                        color: Colors.white.withValues(alpha: 0.15),
                        borderRadius: BorderRadius.circular(12),
                      ),
                      child: const Icon(Icons.camera_alt_rounded, color: Colors.white, size: 24),
                    ),
                    const SizedBox(width: 14),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: const [
                          Text(
                            'Capture & Analyze Sign',
                            style: TextStyle(
                              color: Colors.white,
                              fontSize: 15,
                              fontWeight: FontWeight.w800,
                            ),
                          ),
                          SizedBox(height: 2),
                          Text(
                            'Snapshot via camera or select gallery photo',
                            style: TextStyle(color: Colors.white70, fontSize: 11),
                          ),
                        ],
                      ),
                    ),
                    const Icon(Icons.arrow_forward_ios_rounded, color: Colors.white70, size: 16),
                  ],
                ),
              ),
            ),
          ),
        ),
        const SizedBox(height: 10),

        // Responsive 2-Column Action Grid for Live Stream & Simulator (Zero Overflow)
        Row(
          children: [
            // Live Camera Card
            Expanded(
              child: Material(
                color: Colors.transparent,
                child: InkWell(
                  onTap: () => Navigator.pushNamed(context, '/live_camera'),
                  borderRadius: BorderRadius.circular(14),
                  child: Ink(
                    decoration: BoxDecoration(
                      color: const Color(0xFF0E1626),
                      borderRadius: BorderRadius.circular(14),
                      border: Border.all(color: const Color(0xFF00E5FF).withValues(alpha: 0.35)),
                      boxShadow: [
                        BoxShadow(
                          color: const Color(0xFF00E5FF).withValues(alpha: 0.08),
                          blurRadius: 10,
                          offset: const Offset(0, 2),
                        ),
                      ],
                    ),
                    child: Padding(
                      padding: const EdgeInsets.all(13.0),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Row(
                            mainAxisAlignment: MainAxisAlignment.spaceBetween,
                            children: [
                              Container(
                                width: 34,
                                height: 34,
                                decoration: BoxDecoration(
                                  color: const Color(0xFF00E5FF).withValues(alpha: 0.14),
                                  borderRadius: BorderRadius.circular(9),
                                ),
                                child: const Icon(Icons.videocam_rounded, color: Color(0xFF00E5FF), size: 18),
                              ),
                              const Icon(Icons.arrow_forward, size: 14, color: Color(0xFF00E5FF)),
                            ],
                          ),
                          const SizedBox(height: 10),
                          const Text(
                            'Live Stream',
                            style: TextStyle(
                              fontSize: 13,
                              fontWeight: FontWeight.w800,
                              color: Colors.white,
                            ),
                          ),
                          const SizedBox(height: 2),
                          const Text(
                            'Continuous HUD & Voice',
                            style: TextStyle(fontSize: 10, color: Color(0xFF94A3B8)),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            ),
            const SizedBox(width: 10),

            // Environmental Simulator Card
            Expanded(
              child: Material(
                color: Colors.transparent,
                child: InkWell(
                  onTap: () => Navigator.pushNamed(context, '/simulator'),
                  borderRadius: BorderRadius.circular(14),
                  child: Ink(
                    decoration: BoxDecoration(
                      color: const Color(0xFF0E1626),
                      borderRadius: BorderRadius.circular(14),
                      border: Border.all(color: const Color(0xFFA855F7).withValues(alpha: 0.35)),
                      boxShadow: [
                        BoxShadow(
                          color: const Color(0xFFA855F7).withValues(alpha: 0.08),
                          blurRadius: 10,
                          offset: const Offset(0, 2),
                        ),
                      ],
                    ),
                    child: Padding(
                      padding: const EdgeInsets.all(13.0),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Row(
                            mainAxisAlignment: MainAxisAlignment.spaceBetween,
                            children: [
                              Container(
                                width: 34,
                                height: 34,
                                decoration: BoxDecoration(
                                  color: const Color(0xFFA855F7).withValues(alpha: 0.14),
                                  borderRadius: BorderRadius.circular(9),
                                ),
                                child: const Icon(Icons.tune_rounded, color: Color(0xFFA855F7), size: 18),
                              ),
                              const Icon(Icons.arrow_forward, size: 14, color: Color(0xFFA855F7)),
                            ],
                          ),
                          const SizedBox(height: 10),
                          const Text(
                            'Drift Simulator',
                            style: TextStyle(
                              fontSize: 13,
                              fontWeight: FontWeight.w800,
                              color: Colors.white,
                            ),
                          ),
                          const SizedBox(height: 2),
                          const Text(
                            'Rain, fog & motion blur',
                            style: TextStyle(fontSize: 10, color: Color(0xFF94A3B8)),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ],
        ),
      ],
    );
  }

  // --- Offline Sync Banner ---
  Widget _buildSyncBanner() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: const Color(0xFF1C180B),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: const Color(0xFFF59E0B).withValues(alpha: 0.5)),
      ),
      child: Row(
        children: [
          Container(
            padding: const EdgeInsets.all(8),
            decoration: BoxDecoration(
              color: const Color(0xFFF59E0B).withValues(alpha: 0.15),
              shape: BoxShape.circle,
            ),
            child: const Icon(Icons.cloud_upload_outlined, color: Color(0xFFF59E0B), size: 20),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  '$_unsyncedCount Offline Prediction(s) Pending',
                  style: const TextStyle(color: Colors.white, fontSize: 12, fontWeight: FontWeight.bold),
                ),
                const Text(
                  'Recorded on-device with local ONNX model',
                  style: TextStyle(color: Color(0xFF94A3B8), fontSize: 10.5),
                ),
              ],
            ),
          ),
          ElevatedButton(
            onPressed: _syncing ? null : _quickSync,
            style: ElevatedButton.styleFrom(
              backgroundColor: const Color(0xFFF59E0B),
              foregroundColor: Colors.black,
              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
              minimumSize: const Size(64, 34),
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
            ),
            child: _syncing
                ? const SizedBox(
                    width: 14,
                    height: 14,
                    child: CircularProgressIndicator(strokeWidth: 2, color: Colors.black),
                  )
                : const Text('Sync', style: TextStyle(fontSize: 11, fontWeight: FontWeight.bold)),
          ),
        ],
      ),
    );
  }

  // --- Telemetry Section (Requirements 7, 8) ---
  Widget _buildTelemetrySection() {
    final processed = '${_summary?['total_images_processed'] ?? 0}';
    final avgConf = '${_summary?['avg_confidence_pct'] ?? 92.4}%';
    final driftEvents = '${_summary?['drift_events_detected'] ?? 0}';
    final activeModel = _health?['active_model_version'] ?? 'v1.0.0-baseline';

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: const [
            Text(
              'REAL-TIME SYSTEM TELEMETRY',
              style: TextStyle(
                fontSize: 10.5,
                fontWeight: FontWeight.w800,
                letterSpacing: 1.2,
                color: Color(0xFF64748B),
                fontFamily: 'monospace',
              ),
            ),
            Icon(Icons.insights_rounded, size: 14, color: Color(0xFF64748B)),
          ],
        ),
        const SizedBox(height: 10),

        // 2x2 Telemetry Cards
        LayoutBuilder(
          builder: (context, constraints) {
            // Adaptive aspect ratio to prevent any font or text overflow on different devices
            final double cardWidth = (constraints.maxWidth - 10) / 2;
            final double cardHeight = cardWidth * 0.76;
            final double ratio = cardWidth / cardHeight;

            return GridView.count(
              crossAxisCount: 2,
              crossAxisSpacing: 10,
              mainAxisSpacing: 10,
              shrinkWrap: true,
              physics: const NeverScrollableScrollPhysics(),
              childAspectRatio: ratio,
              children: [
                _buildTelemetryCard(
                  title: 'Processed Signs',
                  value: processed,
                  subtitle: 'Total inferences',
                  icon: Icons.layers_outlined,
                  accentColor: const Color(0xFF38BDF8),
                ),
                _buildTelemetryCard(
                  title: 'Avg Confidence',
                  value: avgConf,
                  subtitle: 'Softmax margin',
                  icon: Icons.verified_outlined,
                  accentColor: const Color(0xFF10B981),
                ),
                _buildTelemetryCard(
                  title: 'Drift Events',
                  value: driftEvents,
                  subtitle: 'KS / MMD alerts',
                  icon: Icons.warning_amber_rounded,
                  accentColor: const Color(0xFFF59E0B),
                ),
                _buildTelemetryCard(
                  title: 'Active Model',
                  value: activeModel.length > 10 ? activeModel.substring(0, 10) : activeModel,
                  subtitle: 'PyTorch 43 Cls',
                  icon: Icons.memory_rounded,
                  accentColor: const Color(0xFFA855F7),
                ),
              ],
            );
          },
        ),
      ],
    );
  }

  Widget _buildTelemetryCard({
    required String title,
    required String value,
    required String subtitle,
    required IconData icon,
    required Color accentColor,
  }) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      decoration: BoxDecoration(
        color: const Color(0xFF0E1626),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: const Color(0xFF1A263D)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Expanded(
                child: Text(
                  title,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(
                    fontSize: 11,
                    fontWeight: FontWeight.w600,
                    color: Color(0xFF94A3B8),
                  ),
                ),
              ),
              Icon(icon, color: accentColor, size: 16),
            ],
          ),
          FittedBox(
            fit: BoxFit.scaleDown,
            alignment: Alignment.centerLeft,
            child: Text(
              value,
              style: TextStyle(
                fontSize: 20,
                fontWeight: FontWeight.w800,
                color: accentColor,
                fontFamily: 'monospace',
                letterSpacing: -0.5,
              ),
            ),
          ),
          Text(
            subtitle,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: const TextStyle(
              fontSize: 10,
              color: Color(0xFF64748B),
              fontWeight: FontWeight.w500,
            ),
          ),
        ],
      ),
    );
  }

  // --- Operations & Modules Section (Requirement 9) ---
  Widget _buildOperationsSection() {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: const [
            Text(
              'PLATFORM CAPABILITIES & AUDIT',
              style: TextStyle(
                fontSize: 10.5,
                fontWeight: FontWeight.w800,
                letterSpacing: 1.2,
                color: Color(0xFF64748B),
                fontFamily: 'monospace',
              ),
            ),
            Icon(Icons.dashboard_customize_outlined, size: 14, color: Color(0xFF64748B)),
          ],
        ),
        const SizedBox(height: 10),

        _buildModuleCard(
          icon: Icons.auto_awesome_rounded,
          title: 'Image Enhancement Pipeline',
          description: '4-view inspection: Denoising, CLAHE, and deblurring',
          category: 'RESTORATION',
          route: '/enhancement',
          accentColor: const Color(0xFF007DFE),
        ),
        _buildModuleCard(
          icon: Icons.show_chart_rounded,
          title: 'Statistical Drift Status',
          description: 'Kolmogorov-Smirnov test and RKHS Maximum Mean Discrepancy',
          category: 'MONITORING',
          route: '/drift',
          accentColor: const Color(0xFFF59E0B),
        ),
        _buildModuleCard(
          icon: Icons.wb_sunny_rounded,
          title: 'Weather & Atmosphere Telemetry',
          description: 'Real atmospheric data paired with camera optical stats',
          category: 'ENVIRONMENT',
          route: '/weather',
          accentColor: const Color(0xFF00E5FF),
        ),
        _buildModuleCard(
          icon: Icons.history_rounded,
          title: 'Prediction Audit History',
          description: 'Local on-device and cloud synchronized recognition logs',
          category: 'TELEMETRY',
          route: '/history',
          accentColor: const Color(0xFF10B981),
        ),
        _buildModuleCard(
          icon: Icons.model_training_rounded,
          title: 'Active Model & Taxonomy',
          description: '43 GTSRB sign classes, taxonomy categories and versioning',
          category: 'NEURAL NET',
          route: '/models',
          accentColor: const Color(0xFFA855F7),
        ),
        _buildModuleCard(
          icon: Icons.settings_rounded,
          title: 'Settings & Cloud Diagnostics',
          description: 'Backend endpoint URL, network ping test and sync',
          category: 'CONFIG',
          route: '/settings',
          accentColor: const Color(0xFF94A3B8),
        ),
      ],
    );
  }

  Widget _buildModuleCard({
    required IconData icon,
    required String title,
    required String description,
    required String category,
    required String route,
    required Color accentColor,
  }) {
    return Container(
      margin: const EdgeInsets.only(bottom: 8),
      decoration: BoxDecoration(
        color: const Color(0xFF0E1626),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: const Color(0xFF1A263D)),
      ),
      child: Material(
        color: Colors.transparent,
        child: InkWell(
          onTap: () => Navigator.pushNamed(context, route),
          borderRadius: BorderRadius.circular(14),
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 14.0, vertical: 12.0),
            child: Row(
              children: [
                // Left Icon with ambient background
                Container(
                  width: 38,
                  height: 38,
                  decoration: BoxDecoration(
                    color: accentColor.withValues(alpha: 0.12),
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(color: accentColor.withValues(alpha: 0.25), width: 1),
                  ),
                  child: Icon(icon, color: accentColor, size: 19),
                ),
                const SizedBox(width: 12),

                // Text body
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        children: [
                          Expanded(
                            child: Text(
                              title,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: const TextStyle(
                                fontSize: 13,
                                fontWeight: FontWeight.w700,
                                color: Colors.white,
                              ),
                            ),
                          ),
                          Container(
                            padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 2),
                            decoration: BoxDecoration(
                              color: const Color(0xFF131F35),
                              borderRadius: BorderRadius.circular(4),
                            ),
                            child: Text(
                              category,
                              style: TextStyle(
                                fontSize: 8,
                                fontWeight: FontWeight.w700,
                                color: accentColor,
                                fontFamily: 'monospace',
                              ),
                            ),
                          ),
                        ],
                      ),
                      const SizedBox(height: 3),
                      Text(
                        description,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(
                          fontSize: 10.5,
                          color: Color(0xFF94A3B8),
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(width: 6),
                const Icon(Icons.chevron_right_rounded, color: Color(0xFF475569), size: 18),
              ],
            ),
          ),
        ),
      ),
    );
  }

  // --- Bottom Navigation Bar (Requirement 12) ---
  Widget _buildBottomNavigationBar() {
    return Container(
      decoration: const BoxDecoration(
        color: Color(0xFF0A101D),
        border: Border(top: BorderSide(color: Color(0xFF1A263D), width: 1)),
      ),
      child: SafeArea(
        top: false,
        child: NavigationBar(
          height: 60,
          backgroundColor: const Color(0xFF0A101D),
          indicatorColor: const Color(0xFF007DFE).withValues(alpha: 0.25),
          selectedIndex: _currentBottomNavIndex,
          onDestinationSelected: _onBottomNavTapped,
          labelBehavior: NavigationDestinationLabelBehavior.alwaysShow,
          destinations: const [
            NavigationDestination(
              icon: Icon(Icons.dashboard_outlined, size: 20),
              selectedIcon: Icon(Icons.dashboard_rounded, color: Color(0xFF38BDF8), size: 20),
              label: 'Hub',
            ),
            NavigationDestination(
              icon: Icon(Icons.videocam_outlined, size: 20),
              selectedIcon: Icon(Icons.videocam_rounded, color: Color(0xFF00E5FF), size: 20),
              label: 'Live',
            ),
            NavigationDestination(
              icon: Icon(Icons.camera_alt_outlined, size: 20),
              selectedIcon: Icon(Icons.camera_alt_rounded, color: Color(0xFF007DFE), size: 20),
              label: 'Capture',
            ),
            NavigationDestination(
              icon: Icon(Icons.history_outlined, size: 20),
              selectedIcon: Icon(Icons.history_rounded, color: Color(0xFF10B981), size: 20),
              label: 'Audit',
            ),
            NavigationDestination(
              icon: Icon(Icons.settings_outlined, size: 20),
              selectedIcon: Icon(Icons.settings_rounded, color: Color(0xFFA855F7), size: 20),
              label: 'Config',
            ),
          ],
        ),
      ),
    );
  }
}
