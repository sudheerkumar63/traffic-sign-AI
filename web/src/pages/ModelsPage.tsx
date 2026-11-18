import React, { useState, useEffect } from 'react';
import { 
  Box, Cpu, RefreshCw, CheckCircle2, RotateCcw, AlertTriangle, ShieldCheck, HardDrive
} from 'lucide-react';
import { api } from '../api/client';

export const ModelsPage: React.FC = () => {
  const [models, setModels] = useState<any[]>([]);
  const [activeModel, setActiveModel] = useState<any>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [actionMsg, setActionMsg] = useState<string | null>(null);

  const loadModels = async () => {
    try {
      const [listRes, activeRes] = await Promise.all([
        api.getModels(),
        api.getActiveModel()
      ]);
      setModels(listRes || []);
      setActiveModel(activeRes);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadModels();
  }, []);

  const handleRollback = async () => {
    try {
      const res = await api.rollbackModel();
      setActionMsg(`Rollback: ${res.message}`);
      await loadModels();
    } catch (err: any) {
      setActionMsg(`Rollback error: ${err.message}`);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">PyTorch Model Management</h1>
          <p className="text-xs text-slate-400 mt-1">
            Active checkpoint weights, domain adaptation versions, and model governance registry.
          </p>
        </div>

        <div className="flex items-center space-x-3">
          <button
            onClick={handleRollback}
            className="flex items-center space-x-1.5 px-3 py-1.5 bg-rose-950/60 hover:bg-rose-900 text-rose-300 rounded-lg text-xs font-medium border border-rose-800 transition"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>Rollback to Baseline</span>
          </button>
          <button
            onClick={loadModels}
            className="flex items-center space-x-1.5 px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-300 rounded-lg text-xs font-medium border border-slate-700 transition"
          >
            <RefreshCw className="w-3.5 h-3.5 text-slate-400" />
            <span>Refresh Registry</span>
          </button>
        </div>
      </div>

      {actionMsg && (
        <div className="p-3 bg-brand-950/60 rounded-xl border border-brand-800 text-xs text-brand-300 font-mono">
          {actionMsg}
        </div>
      )}

      {/* Active Model Spotlight Card */}
      {activeModel && (
        <div className="bg-gradient-to-r from-slate-900 to-slate-900/90 border border-brand-500/40 rounded-xl p-6 shadow-xl space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <div className="flex items-center space-x-2.5">
              <span className="w-3 h-3 rounded-full bg-emerald-500 animate-pulse" />
              <h2 className="text-base font-bold text-white tracking-tight">Currently Active Production Checkpoint</h2>
            </div>
            <span className="text-xs font-mono px-3 py-1 rounded-full bg-emerald-950 text-emerald-400 border border-emerald-800 font-bold">
              LIVE DEPLOYMENT
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-4 gap-4 text-xs font-mono">
            <div className="p-3 bg-slate-950 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-500 uppercase block">Version Tag</span>
              <span className="text-sm font-bold text-white">{activeModel.version_tag}</span>
            </div>
            <div className="p-3 bg-slate-950 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-500 uppercase block">Weight File</span>
              <span className="text-sm font-bold text-brand-300 truncate block">{activeModel.checkpoint_path}</span>
            </div>
            <div className="p-3 bg-slate-950 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-500 uppercase block">Classes Output</span>
              <span className="text-sm font-bold text-white">{activeModel.num_classes} Classes</span>
            </div>
            <div className="p-3 bg-slate-950 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-500 uppercase block">Compute Hardware</span>
              <span className="text-sm font-bold text-emerald-400 uppercase">{activeModel.device}</span>
            </div>
          </div>
        </div>
      )}

      {/* Models Registry Table */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl shadow-lg overflow-hidden space-y-4 p-5">
        <h2 className="text-sm font-semibold text-slate-200 border-b border-slate-800 pb-3">
          Registered Model Versions & Checkpoints
        </h2>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-950 text-slate-400 font-mono uppercase text-[10px]">
              <tr>
                <th className="p-3.5">Version Tag</th>
                <th className="p-3.5">Filename</th>
                <th className="p-3.5">Clear Accuracy</th>
                <th className="p-3.5">Adverse Accuracy</th>
                <th className="p-3.5">Status</th>
                <th className="p-3.5">Registered</th>
                <th className="p-3.5">Notes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-sans">
              {models.map((m) => (
                <tr key={m.id} className="hover:bg-slate-800/40 transition">
                  <td className="p-3.5 font-mono font-bold text-white flex items-center space-x-2">
                    {m.is_active && <span className="w-2 h-2 rounded-full bg-emerald-500" />}
                    <span>{m.version_tag}</span>
                  </td>
                  <td className="p-3.5 font-mono text-slate-400">{m.filename}</td>
                  <td className="p-3.5 font-mono text-emerald-400 font-bold">
                    {(m.clear_accuracy * 100).toFixed(1)}%
                  </td>
                  <td className="p-3.5 font-mono text-brand-300 font-bold">
                    {(m.adverse_accuracy * 100).toFixed(1)}%
                  </td>
                  <td className="p-3.5">
                    <span className={`px-2 py-0.5 rounded text-[10px] font-mono font-bold ${
                      m.is_active ? 'bg-emerald-950 text-emerald-400 border border-emerald-800' : 'bg-slate-800 text-slate-400'
                    }`}>
                      {m.status.toUpperCase()}
                    </span>
                  </td>
                  <td className="p-3.5 font-mono text-slate-400 text-[11px]">
                    {new Date(m.created_at).toLocaleDateString()}
                  </td>
                  <td className="p-3.5 text-slate-400 max-w-xs truncate">{m.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
