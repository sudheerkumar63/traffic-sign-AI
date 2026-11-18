import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import '../services/api_service.dart';
import '../services/offline_inference_service.dart';

class PredictionHistoryScreen extends StatefulWidget {
  const PredictionHistoryScreen({super.key});

  @override
  State<PredictionHistoryScreen> createState() => _PredictionHistoryScreenState();
}

class _PredictionHistoryScreenState extends State<PredictionHistoryScreen> {
  List<Map<String, dynamic>> _records = [];
  bool _loading = true;
  bool _syncing = false;
  int _unsyncedCount = 0;
  String? _syncMessage;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    setState(() => _loading = true);
    final api = Provider.of<ApiService>(context, listen: false);
    final offline = Provider.of<OfflineInferenceService>(context, listen: false);

    // 1. Fetch local offline history
    final localRecords = await offline.getLocalHistory();
    _unsyncedCount = await offline.getUnsyncedCount();

    // 2. Fetch cloud history if online
    List<Map<String, dynamic>> cloudRecords = [];
    if (!api.forceOffline) {
      try {
        final res = await api.getHistory(limit: 50);
        final raw = res['records'] as List<dynamic>? ?? [];
        cloudRecords = raw.map((e) => Map<String, dynamic>.from(e as Map)).toList();
      } catch (_) {
        // Cloud unreachable, purely use local records
      }
    }

    // 3. Merge & Deduplicate
    final combined = <Map<String, dynamic>>[];
    final seen = <String>{};

    for (final loc in localRecords) {
      final key = '${loc['timestamp']}_${loc['predicted_class_id']}';
      if (!seen.contains(key)) {
        seen.add(key);
        combined.add({
          ...loc,
          'is_local_offline': true,
        });
      }
    }

    for (final c in cloudRecords) {
      final key = '${c['timestamp']}_${c['predicted_class_id']}';
      if (!seen.contains(key)) {
        seen.add(key);
        combined.add({
          ...c,
          'is_local_offline': false,
        });
      }
    }

    // Sort by timestamp desc
    combined.sort((a, b) {
      final ta = a['timestamp']?.toString() ?? '';
      final tb = b['timestamp']?.toString() ?? '';
      return tb.compareTo(ta);
    });

    if (mounted) {
      setState(() {
        _records = combined;
        _loading = false;
      });
    }
  }

  Future<void> _performSync() async {
    final api = Provider.of<ApiService>(context, listen: false);
    final offline = Provider.of<OfflineInferenceService>(context, listen: false);

    setState(() {
      _syncing = true;
      _syncMessage = null;
    });

    try {
      final res = await offline.syncWithCloud(api.baseUrl);
      if (res['status'] == 'SUCCESS') {
        final count = res['synced_count'] ?? 0;
        final dup = res['duplicates_ignored'] ?? 0;
        if (mounted) {
          ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(
              content: Text('Successfully synced $count offline prediction(s) to cloud database! ($dup duplicates)'),
              backgroundColor: Colors.green,
            ),
          );
        }
      } else if (res['status'] == 'ALREADY_SYNCED') {
        if (mounted) {
          ScaffoldMessenger.of(context).showSnackBar(
            const SnackBar(content: Text('All local predictions are already synchronized.')),
          );
        }
      } else {
        if (mounted) {
          ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(
              content: Text('Sync could not complete: ${res['error'] ?? res['status']}'),
              backgroundColor: Colors.orange,
            ),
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
        await _load();
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF090D16),
      appBar: AppBar(
        backgroundColor: const Color(0xFF0F172A),
        title: const Text('Prediction History', style: TextStyle(fontSize: 16, color: Colors.white, fontWeight: FontWeight.bold)),
        actions: [
          IconButton(icon: const Icon(Icons.refresh, color: Colors.white70), onPressed: _load),
        ],
      ),
      body: Column(
        children: [
          // Offline Sync Banner
          if (_unsyncedCount > 0)
            Container(
              margin: const EdgeInsets.all(12),
              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
              decoration: BoxDecoration(
                color: const Color(0xFF1E293B),
                borderRadius: BorderRadius.circular(12),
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
                          '$_unsyncedCount Offline Prediction(s) Pending',
                          style: const TextStyle(color: Colors.white, fontSize: 12, fontWeight: FontWeight.bold),
                        ),
                        const Text(
                          'Saved on device. Tap sync when internet is connected.',
                          style: TextStyle(color: Colors.white54, fontSize: 10),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(width: 8),
                  ElevatedButton(
                    onPressed: _syncing ? null : _performSync,
                    style: ElevatedButton.styleFrom(
                      backgroundColor: Colors.orangeAccent,
                      foregroundColor: Colors.black,
                      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                      minimumSize: const Size(60, 32),
                      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
                    ),
                    child: _syncing
                        ? const SizedBox(width: 14, height: 14, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.black))
                        : const Text('Sync', style: TextStyle(fontSize: 12, fontWeight: FontWeight.bold)),
                  ),
                ],
              ),
            ),

          Expanded(
            child: _loading
                ? const Center(child: CircularProgressIndicator(color: Color(0xFF0C8EE9)))
                : _records.isEmpty
                    ? const Center(
                        child: Text('No classification history records yet.', style: TextStyle(color: Colors.white54, fontSize: 12)),
                      )
                    : ListView.builder(
                        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
                        itemCount: _records.length,
                        itemBuilder: (context, idx) {
                          final r = _records[idx];
                          final confVal = (r['confidence'] as num?)?.toDouble() ?? 0.0;
                          final conf = (confVal * 100).toStringAsFixed(1);
                          final className = r['predicted_class_name'] ?? 'Unknown';
                          final classId = r['predicted_class_id'] ?? -1;
                          final category = r['category'] ?? 'General';
                          final source = r['source'] ?? 'unknown';
                          final latency = (r['latency_ms'] as num?)?.toDouble() ?? 0.0;
                          final isLocalOffline = r['is_local_offline'] == true;
                          final isSynced = r['synced'] == true;

                          return Container(
                            margin: const EdgeInsets.only(bottom: 8),
                            padding: const EdgeInsets.all(12),
                            decoration: BoxDecoration(
                              color: const Color(0xFF131B2E),
                              borderRadius: BorderRadius.circular(12),
                              border: Border.all(
                                color: isLocalOffline && !isSynced
                                    ? Colors.orangeAccent.withValues(alpha: 0.4)
                                    : const Color(0xFF1E293B),
                              ),
                            ),
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Row(
                                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                                  children: [
                                    Expanded(
                                      child: Text(
                                        className,
                                        style: const TextStyle(fontSize: 13, fontWeight: FontWeight.bold, color: Colors.white),
                                        overflow: TextOverflow.ellipsis,
                                      ),
                                    ),
                                    Text(
                                      '$conf%',
                                      style: const TextStyle(fontSize: 13, fontWeight: FontWeight.bold, color: Colors.greenAccent, fontFamily: 'monospace'),
                                    ),
                                  ],
                                ),
                                const SizedBox(height: 6),
                                Row(
                                  children: [
                                    // Badge for offline / synced / cloud
                                    if (isLocalOffline && !isSynced)
                                      Container(
                                        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                                        margin: const EdgeInsets.only(right: 6),
                                        decoration: BoxDecoration(
                                          color: Colors.orange.withValues(alpha: 0.2),
                                          borderRadius: BorderRadius.circular(4),
                                          border: Border.all(color: Colors.orangeAccent.withValues(alpha: 0.5), width: 0.5),
                                        ),
                                        child: const Text('OFFLINE (UNSYNCED)', style: TextStyle(fontSize: 9, color: Colors.orangeAccent, fontWeight: FontWeight.bold)),
                                      )
                                    else if (isLocalOffline && isSynced)
                                      Container(
                                        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                                        margin: const EdgeInsets.only(right: 6),
                                        decoration: BoxDecoration(
                                          color: Colors.blue.withValues(alpha: 0.2),
                                          borderRadius: BorderRadius.circular(4),
                                          border: Border.all(color: Colors.blueAccent.withValues(alpha: 0.5), width: 0.5),
                                        ),
                                        child: const Text('OFFLINE (SYNCED)', style: TextStyle(fontSize: 9, color: Colors.blueAccent, fontWeight: FontWeight.bold)),
                                      )
                                    else
                                      Container(
                                        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                                        margin: const EdgeInsets.only(right: 6),
                                        decoration: BoxDecoration(
                                          color: Colors.green.withValues(alpha: 0.15),
                                          borderRadius: BorderRadius.circular(4),
                                        ),
                                        child: const Text('CLOUD API', style: TextStyle(fontSize: 9, color: Colors.greenAccent)),
                                      ),
                                    Expanded(
                                      child: Text(
                                        'Cls #$classId • $category',
                                        style: const TextStyle(fontSize: 10, color: Colors.white54),
                                        overflow: TextOverflow.ellipsis,
                                      ),
                                    ),
                                    Text(
                                      '${latency.toStringAsFixed(0)} ms',
                                      style: const TextStyle(fontSize: 10, color: Colors.white38, fontFamily: 'monospace'),
                                    ),
                                  ],
                                ),
                              ],
                            ),
                          );
                        },
                      ),
          ),
        ],
      ),
    );
  }
}
