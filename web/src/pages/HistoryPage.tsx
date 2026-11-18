import React, { useState, useEffect } from 'react';
import { 
  History, Search, Filter, RefreshCw, Eye, X, CheckCircle2, AlertTriangle, Layers
} from 'lucide-react';
import { api } from '../api/client';

export const HistoryPage: React.FC = () => {
  const [records, setRecords] = useState<any[]>([]);
  const [total, setTotal] = useState<number>(0);
  const [sourceFilter, setSourceFilter] = useState<string>('');
  const [searchTerm, setSearchTerm] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(true);
  const [selectedRecord, setSelectedRecord] = useState<any | null>(null);

  const loadHistory = async () => {
    setLoading(true);
    try {
      const res = await api.getHistory(100, 0, sourceFilter || undefined);
      setRecords(res.records || []);
      setTotal(res.total || 0);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadHistory();
  }, [sourceFilter]);

  const filtered = records.filter((r) => {
    if (!searchTerm) return true;
    const term = searchTerm.toLowerCase();
    return (
      r.predicted_class_name.toLowerCase().includes(term) ||
      r.category.toLowerCase().includes(term) ||
      String(r.predicted_class_id).includes(term)
    );
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Prediction History</h1>
          <p className="text-xs text-slate-400 mt-1">
            Audit log of all classification inferences across Web upload, live camera, and environmental simulation sessions.
          </p>
        </div>

        <button
          onClick={loadHistory}
          className="flex items-center space-x-1.5 px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-300 rounded-lg text-xs font-medium border border-slate-700 transition"
        >
          <RefreshCw className="w-3.5 h-3.5 text-slate-400" />
          <span>Refresh</span>
        </button>
      </div>

      {/* Filter & Search Bar */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 shadow-lg flex flex-col sm:flex-row gap-3 items-center justify-between">
        <div className="relative w-full sm:w-80">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
          <input
            type="text"
            placeholder="Search by sign name, category, or class ID..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="w-full pl-9 pr-3 py-1.5 bg-slate-950 border border-slate-700 text-slate-200 rounded-lg text-xs"
          />
        </div>

        <div className="flex items-center space-x-2 w-full sm:w-auto">
          <Filter className="w-4 h-4 text-slate-400" />
          <select
            value={sourceFilter}
            onChange={(e) => setSourceFilter(e.target.value)}
            className="bg-slate-950 border border-slate-700 text-slate-200 rounded-lg px-3 py-1.5 text-xs font-mono"
          >
            <option value="">All Sources</option>
            <option value="upload">Upload</option>
            <option value="camera">Camera</option>
            <option value="simulator">Simulator</option>
          </select>
          <span className="text-xs text-slate-500 font-mono">
            Showing {filtered.length} of {total}
          </span>
        </div>
      </div>

      {/* History Table */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl shadow-lg overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-950 text-slate-400 font-mono uppercase text-[10px]">
              <tr>
                <th className="p-3.5">ID</th>
                <th className="p-3.5">Timestamp</th>
                <th className="p-3.5">Source</th>
                <th className="p-3.5">Predicted Class</th>
                <th className="p-3.5">Category</th>
                <th className="p-3.5">Confidence</th>
                <th className="p-3.5">Entropy</th>
                <th className="p-3.5">Margin</th>
                <th className="p-3.5">Quality</th>
                <th className="p-3.5 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-sans">
              {filtered.length > 0 ? (
                filtered.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-800/40 transition">
                    <td className="p-3.5 font-mono text-slate-500">#{r.id}</td>
                    <td className="p-3.5 font-mono text-slate-400 text-[11px]">
                      {new Date(r.timestamp).toLocaleString()}
                    </td>
                    <td className="p-3.5">
                      <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">
                        {r.source}
                      </span>
                    </td>
                    <td className="p-3.5 font-semibold text-white">
                      {r.predicted_class_name}
                    </td>
                    <td className="p-3.5 text-slate-400">{r.category}</td>
                    <td className="p-3.5 font-mono font-bold text-emerald-400">
                      {(r.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="p-3.5 font-mono text-slate-300">{r.entropy.toFixed(2)} b</td>
                    <td className="p-3.5 font-mono text-slate-300">{r.margin.toFixed(2)}</td>
                    <td className="p-3.5 font-mono text-slate-300">{r.image_quality_score}/100</td>
                    <td className="p-3.5 text-right">
                      <button
                        onClick={() => setSelectedRecord(r)}
                        className="px-2.5 py-1 bg-brand-900/60 hover:bg-brand-800 text-brand-200 rounded text-[11px] font-medium border border-brand-700/60 transition inline-flex items-center space-x-1"
                      >
                        <Eye className="w-3 h-3" />
                        <span>Inspect</span>
                      </button>
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={10} className="p-8 text-center text-slate-500 font-mono">
                    {loading ? 'Loading prediction records...' : 'No matching history records found.'}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Record Inspection Modal */}
      {selectedRecord && (
        <div className="fixed inset-0 bg-slate-950/80 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-slate-900 border border-slate-800 rounded-2xl max-w-xl w-full p-6 space-y-4 shadow-2xl relative">
            <button
              onClick={() => setSelectedRecord(null)}
              className="absolute top-4 right-4 text-slate-400 hover:text-white p-1 rounded-lg"
            >
              <X className="w-5 h-5" />
            </button>

            <div className="flex items-center space-x-2 border-b border-slate-800 pb-3">
              <span className="text-xs font-mono px-2 py-0.5 rounded bg-brand-950 text-brand-300 border border-brand-800">
                Record #{selectedRecord.id}
              </span>
              <h2 className="text-sm font-bold text-white">Prediction Telemetry Details</h2>
            </div>

            <div className="space-y-3 text-xs">
              <div className="p-4 bg-slate-950 rounded-xl border border-slate-800 space-y-2">
                <div className="flex justify-between items-center">
                  <span className="font-semibold text-slate-400 uppercase font-mono text-[10px]">Predicted Traffic Sign:</span>
                  <span className="font-mono font-bold text-emerald-400 text-sm">
                    {(selectedRecord.confidence * 100).toFixed(1)}% Confidence
                  </span>
                </div>
                <div className="text-base font-bold text-white">{selectedRecord.predicted_class_name}</div>
                <div className="text-slate-400">Class ID #{selectedRecord.predicted_class_id} • Category: {selectedRecord.category}</div>
              </div>

              <div className="grid grid-cols-2 gap-3 font-mono text-[11px]">
                <div className="p-3 bg-slate-950 rounded-lg border border-slate-800">
                  <span className="text-slate-500 block text-[10px] uppercase">Shannon Entropy:</span>
                  <span className="text-slate-200 font-bold">{selectedRecord.entropy.toFixed(3)} bits</span>
                </div>
                <div className="p-3 bg-slate-950 rounded-lg border border-slate-800">
                  <span className="text-slate-500 block text-[10px] uppercase">Margin Gap:</span>
                  <span className="text-slate-200 font-bold">{selectedRecord.margin.toFixed(3)}</span>
                </div>
                <div className="p-3 bg-slate-950 rounded-lg border border-slate-800">
                  <span className="text-slate-500 block text-[10px] uppercase">Inference Latency:</span>
                  <span className="text-slate-200 font-bold">{selectedRecord.latency_ms.toFixed(1)} ms</span>
                </div>
                <div className="p-3 bg-slate-950 rounded-lg border border-slate-800">
                  <span className="text-slate-500 block text-[10px] uppercase">Quality Score:</span>
                  <span className="text-slate-200 font-bold">{selectedRecord.image_quality_score}/100</span>
                </div>
              </div>

              {selectedRecord.top5 && selectedRecord.top5.length > 0 && (
                <div className="space-y-2 pt-1 border-t border-slate-800">
                  <div className="font-semibold text-slate-300 font-mono text-[11px]">Top-5 Softmax Predictions:</div>
                  <div className="space-y-1">
                    {selectedRecord.top5.map((c: any, i: number) => (
                      <div key={i} className="flex justify-between items-center text-[11px] p-1.5 bg-slate-950/60 rounded">
                        <span className="text-slate-300 truncate max-w-[280px]">{c.class_name}</span>
                        <span className="font-mono font-bold text-slate-200">{c.percentage}%</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>

            <div className="pt-2 text-right">
              <button
                onClick={() => setSelectedRecord(null)}
                className="px-4 py-2 bg-slate-800 hover:bg-slate-700 text-slate-200 rounded-lg text-xs font-medium transition"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
