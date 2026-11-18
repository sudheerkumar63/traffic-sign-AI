import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import '../services/api_service.dart';

class ModelStatusScreen extends StatefulWidget {
  const ModelStatusScreen({super.key});

  @override
  State<ModelStatusScreen> createState() => _ModelStatusScreenState();
}

class _ModelStatusScreenState extends State<ModelStatusScreen> {
  List<dynamic> _models = [];
  Map<String, dynamic>? _health;
  Map<String, dynamic>? _datasetStats;
  bool _loading = true;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    setState(() => _loading = true);
    final api = Provider.of<ApiService>(context, listen: false);
    try {
      final list = await api.getModels();
      final hlth = await api.getHealth();
      final dstats = await api.getDatasetStats();
      if (mounted) {
        setState(() {
          _models = list;
          _health = hlth;
          _datasetStats = dstats;
        });
      }
    } catch (_) {}
    if (mounted) setState(() => _loading = false);
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF070B14),
      appBar: AppBar(
        backgroundColor: const Color(0xFF0A101D),
        title: const Text('Model Checkpoints & Status', style: TextStyle(fontSize: 16, color: Colors.white)),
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
                  // Active Model Spotlight
                  Container(
                    padding: const EdgeInsets.all(18),
                    decoration: BoxDecoration(
                      gradient: const LinearGradient(
                        colors: [Color(0xFF007DFE), Color(0xFF0057B3)],
                      ),
                      borderRadius: BorderRadius.circular(16),
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        const Text('ACTIVE CHECKPOINT', style: TextStyle(fontSize: 10, fontWeight: FontWeight.bold, color: Colors.white70, letterSpacing: 1.1)),
                        const SizedBox(height: 6),
                        Text(
                          _health?['active_model_version'] ?? 'v1.0.0-baseline',
                          style: const TextStyle(fontSize: 20, fontWeight: FontWeight.bold, color: Colors.white),
                        ),
                        const SizedBox(height: 8),
                        Text(
                          'PyTorch TrafficSignCNN • 43 Classes • Hardware: ${(_health?['device'] ?? 'CPU').toString().toUpperCase()}',
                          style: const TextStyle(fontSize: 11, color: Colors.white70),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 16),

                  // Official GTSRB Dataset Verification Card
                  if (_datasetStats?['official_gtsrb'] != null) ...[
                    Builder(
                      builder: (context) {
                        final gtsrb = _datasetStats!['official_gtsrb'] as Map<String, dynamic>;
                        final isVerified = gtsrb['verified'] == true;
                        final trainImgs = gtsrb['training_set']?['total_images'] ?? 0;
                        final testImgs = gtsrb['test_set']?['total_images'] ?? 0;
                        final totalImgs = gtsrb['total_dataset_images'] ?? (trainImgs + testImgs);

                        return Container(
                          padding: const EdgeInsets.all(16),
                          decoration: BoxDecoration(
                            color: isVerified ? const Color(0xFF06281E) : const Color(0xFF261905),
                            borderRadius: BorderRadius.circular(16),
                            border: Border.all(
                              color: isVerified ? const Color(0xFF10B981) : const Color(0xFFF59E0B),
                              width: 1.2,
                            ),
                          ),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Row(
                                children: [
                                  Icon(
                                    isVerified ? Icons.verified : Icons.sync,
                                    size: 16,
                                    color: isVerified ? const Color(0xFF10B981) : const Color(0xFFF59E0B),
                                  ),
                                  const SizedBox(width: 8),
                                  Text(
                                    isVerified ? 'OFFICIAL GTSRB BENCHMARK VERIFIED' : 'GTSRB BENCHMARK SYNCING',
                                    style: TextStyle(
                                      fontSize: 10,
                                      fontWeight: FontWeight.bold,
                                      color: isVerified ? const Color(0xFF6EE7B7) : const Color(0xFFFCD34D),
                                      letterSpacing: 1.0,
                                    ),
                                  ),
                                ],
                              ),
                              const SizedBox(height: 10),
                              Text(
                                '$totalImgs Total Official Benchmark Images',
                                style: const TextStyle(fontSize: 15, fontWeight: FontWeight.bold, color: Colors.white),
                              ),
                              const SizedBox(height: 6),
                              Text(
                                'Train: $trainImgs PPM images (43 classes) • Test: $testImgs images with GT labels',
                                style: const TextStyle(fontSize: 11, color: Colors.white70),
                              ),
                            ],
                          ),
                        );
                      },
                    ),
                    const SizedBox(height: 20),
                  ],

                  const Text('REGISTERED CHECKPOINTS', style: TextStyle(fontSize: 11, fontWeight: FontWeight.bold, color: Colors.white38, letterSpacing: 1.1)),
                  const SizedBox(height: 10),

                  ..._models.map((m) {
                    final isActive = m['is_active'] == true;
                    return Container(
                      margin: const EdgeInsets.only(bottom: 10),
                      padding: const EdgeInsets.all(14),
                      decoration: BoxDecoration(
                        color: const Color(0xFF0E1626),
                        borderRadius: BorderRadius.circular(14),
                        border: Border.all(
                          color: isActive ? const Color(0xFF007DFE) : const Color(0xFF1A263D),
                          width: isActive ? 1.5 : 1.0,
                        ),
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Row(
                            mainAxisAlignment: MainAxisAlignment.spaceBetween,
                            children: [
                              Text(m['version_tag'], style: const TextStyle(fontSize: 14, fontWeight: FontWeight.bold, color: Colors.white)),
                              Container(
                                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                                decoration: BoxDecoration(
                                  color: isActive ? const Color(0xFF10B981).withValues(alpha: 0.2) : const Color(0xFF1A263D),
                                  borderRadius: BorderRadius.circular(6),
                                ),
                                child: Text(
                                  m['status'].toString().toUpperCase(),
                                  style: TextStyle(
                                    fontSize: 10,
                                    fontWeight: FontWeight.bold,
                                    color: isActive ? const Color(0xFF10B981) : Colors.white60,
                                  ),
                                ),
                              ),
                            ],
                          ),
                          const SizedBox(height: 6),
                          Text('Weight file: ${m['filename']}', style: const TextStyle(fontSize: 11, color: Colors.white60, fontFamily: 'monospace')),
                          const SizedBox(height: 8),
                          Row(
                            children: [
                              Text('Clear: ${((m['clear_accuracy'] as num) * 100).toStringAsFixed(1)}%', style: const TextStyle(fontSize: 11, color: Colors.greenAccent, fontFamily: 'monospace')),
                              const SizedBox(width: 14),
                              Text('Adverse: ${((m['adverse_accuracy'] as num) * 100).toStringAsFixed(1)}%', style: const TextStyle(fontSize: 11, color: Color(0xFF38BDF8), fontFamily: 'monospace')),
                            ],
                          ),
                        ],
                      ),
                    );
                  }),
                ],
              ),
            ),
    );
  }
}
