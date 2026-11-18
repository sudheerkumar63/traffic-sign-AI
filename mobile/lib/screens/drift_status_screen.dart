import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import '../services/api_service.dart';

class DriftStatusScreen extends StatefulWidget {
  const DriftStatusScreen({super.key});

  @override
  State<DriftStatusScreen> createState() => _DriftStatusScreenState();
}

class _DriftStatusScreenState extends State<DriftStatusScreen> {
  Map<String, dynamic>? _status;
  bool _loading = true;

  @override
  void initState() {
    super.initState();
    _loadStatus();
  }

  Future<void> _loadStatus() async {
    setState(() => _loading = true);
    final api = Provider.of<ApiService>(context, listen: false);
    try {
      final res = await api.getDriftStatus();
      if (mounted) setState(() => _status = res);
    } catch (_) {}
    if (mounted) setState(() => _loading = false);
  }

  @override
  Widget build(BuildContext context) {
    final eval = _status?['drift_evaluation'];

    return Scaffold(
      backgroundColor: const Color(0xFF090D16),
      appBar: AppBar(
        backgroundColor: const Color(0xFF0F172A),
        title: const Text('Statistical Drift Status', style: TextStyle(fontSize: 16, color: Colors.white)),
        actions: [
          IconButton(icon: const Icon(Icons.refresh, color: Colors.white70), onPressed: _loadStatus),
        ],
      ),
      body: _loading
          ? const Center(child: CircularProgressIndicator(color: Color(0xFF0C8EE9)))
          : SingleChildScrollView(
              padding: const EdgeInsets.all(16.0),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  // Verdict Card
                  Container(
                    padding: const EdgeInsets.all(18),
                    decoration: BoxDecoration(
                      color: const Color(0xFF131B2E),
                      borderRadius: BorderRadius.circular(16),
                      border: Border.all(color: const Color(0xFF1E293B)),
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        const Text('DRIFT VERDICT', style: TextStyle(fontSize: 10, fontWeight: FontWeight.bold, color: Colors.white38, letterSpacing: 1.1)),
                        const SizedBox(height: 8),
                        Row(
                          children: [
                            Icon(
                              eval?['drift_detected'] == true ? Icons.warning_amber_rounded : Icons.check_circle_outline,
                              color: eval?['drift_detected'] == true ? Colors.amberAccent : Colors.greenAccent,
                              size: 28,
                            ),
                            const SizedBox(width: 10),
                            Expanded(
                              child: Text(
                                eval?['drift_detected'] == true ? (eval['drift_severity'] ?? 'Drift Detected') : 'In-Distribution (Normal)',
                                style: TextStyle(
                                  fontSize: 16,
                                  fontWeight: FontWeight.bold,
                                  color: eval?['drift_detected'] == true ? Colors.amberAccent : Colors.greenAccent,
                                ),
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 8),
                        Text(
                          'Sliding Buffer: ${_status?['current_buffer_count'] ?? 0} / ${_status?['buffer_max_size'] ?? 200} frame embeddings',
                          style: const TextStyle(fontSize: 12, color: Colors.white60),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 16),

                  // MMD & KS Metric Cards
                  Row(
                    children: [
                      Expanded(
                        child: _metricBox(
                          'MMD Divergence',
                          '${eval?['mmd']?['value'] ?? 0.000}',
                          'Threshold: > 0.045',
                          Icons.insights,
                          const Color(0xFF0C8EE9),
                        ),
                      ),
                      const SizedBox(width: 12),
                      Expanded(
                        child: _metricBox(
                          'KS Shifted Dims',
                          '${eval?['ks_test']?['drift_percentage'] ?? 0.0}%',
                          'FDR Alpha: 0.05',
                          Icons.trending_down,
                          Colors.amberAccent,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 16),

                  // Methodology Note
                  Container(
                    padding: const EdgeInsets.all(16),
                    decoration: BoxDecoration(
                      color: const Color(0xFF131B2E),
                      borderRadius: BorderRadius.circular(16),
                      border: Border.all(color: const Color(0xFF1E293B)),
                    ),
                    child: const Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text('Dual-Testing Methodology & Limitations', style: TextStyle(fontSize: 13, fontWeight: FontWeight.bold, color: Colors.white)),
                        SizedBox(height: 8),
                        Text(
                          '• 1D Kolmogorov-Smirnov test evaluates marginal shifts along 128 CNN feature dimensions with Benjamini-Hochberg FDR correction.\n'
                          '• Maximum Mean Discrepancy (MMD) evaluates multivariate divergence in RKHS using an adaptive RBF kernel.\n'
                          '• A single 1D KS test does not constitute multivariate proof of domain drift; dual testing prevents false alarms.',
                          style: TextStyle(fontSize: 11, color: Colors.white60, height: 1.5),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
    );
  }

  Widget _metricBox(String title, String val, String sub, IconData icon, Color color) {
    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: const Color(0xFF131B2E),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: const Color(0xFF1E293B)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(title, style: const TextStyle(fontSize: 11, color: Colors.white60)),
              Icon(icon, color: color, size: 16),
            ],
          ),
          const SizedBox(height: 8),
          Text(val, style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold, color: color, fontFamily: 'monospace')),
          const SizedBox(height: 4),
          Text(sub, style: const TextStyle(fontSize: 10, color: Colors.white38)),
        ],
      ),
    );
  }
}
