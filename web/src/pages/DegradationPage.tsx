import React, { useState, useEffect } from 'react';
import { 
  AlertTriangle, RefreshCw, Sliders, CheckCircle2, ShieldAlert, 
  Activity, ArrowRight, Gauge, Settings2
} from 'lucide-react';
import { api } from '../api/client';

export const DegradationPage: React.FC = () => {
  const [status, setStatus] = useState<any>(null);
  const [alerts, setAlerts] = useState<any[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [saving, setSaving] = useState<boolean>(false);
  const [saveMsg, setSaveMsg] = useState<string | null>(null);

  // Form states for thresholds
  const [minConfidence, setMinConfidence] = useState<number>(0.65);
  const [maxEntropy, setMaxEntropy] = useState<number>(1.85);
  const [minMargin, setMinMargin] = useState<number>(0.25);
  const [windowSize, setWindowSize] = useState<number>(50);

  const loadData = async () => {
    try {
      const [statusRes, alertsRes] = await Promise.all([
        api.getDegradationStatus(),
        api.getDegradationAlerts()
      ]);
      setStatus(statusRes);
      setAlerts(alertsRes || []);
      if (statusRes?.thresholds) {
        setMinConfidence(statusRes.thresholds.min_confidence);
        setMaxEntropy(statusRes.thresholds.max_entropy);
        setMinMargin(statusRes.thresholds.min_margin);
        setWindowSize(statusRes.window_size);
      }
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
    const interval = setInterval(loadData, 10000);
    return () => clearInterval(interval);
  }, []);

  const handleSaveThresholds = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setSaveMsg(null);
    try {
      await api.updateDegradationConfig({
        min_confidence: minConfidence,
        max_entropy: maxEntropy,
        min_margin: minMargin,
        window_size: windowSize
      });
      setSaveMsg('Degradation thresholds updated successfully.');
      await loadData();
    } catch (err: any) {
      setSaveMsg(`Error: ${err.message || 'Update failed'}`);
    } finally {
      setSaving(false);
    }
  };

  const metrics = status?.current_metrics || { avg_confidence: 0.90, avg_entropy: 0.45, avg_margin: 0.85 };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Model Degradation Monitoring</h1>
          <p className="text-xs text-slate-400 mt-1">
            Tracks rolling confidence drops, Shannon entropy uncertainty increases, and top-1/top-2 margin shrinkage to flag domain decay.
          </p>
        </div>

        <button
          onClick={loadData}
          className="flex items-center space-x-1.5 px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-300 rounded-lg text-xs font-medium border border-slate-700 transition"
        >
          <RefreshCw className="w-3.5 h-3.5 text-slate-400" />
          <span>Refresh Metrics</span>
        </button>
      </div>

      {/* Degradation State Banner */}
      <div className={`p-5 rounded-xl border flex flex-col sm:flex-row sm:items-center justify-between gap-4 shadow-lg ${
        status?.is_degraded
          ? 'bg-rose-950/40 border-rose-800/80 text-rose-200'
          : 'bg-emerald-950/30 border-emerald-800/70 text-emerald-200'
      }`}>
        <div className="flex items-center space-x-3">
          <div className={`w-10 h-10 rounded-xl flex items-center justify-center ${
            status?.is_degraded ? 'bg-rose-900/60 text-rose-300' : 'bg-emerald-900/60 text-emerald-300'
          }`}>
            {status?.is_degraded ? <AlertTriangle className="w-6 h-6" /> : <CheckCircle2 className="w-6 h-6" />}
          </div>
          <div>
            <div className="text-base font-bold">
              {status?.is_degraded ? 'Model Degradation Active — Fine-Tuning Recommended' : 'Model Operating Normally'}
            </div>
            <div className="text-xs opacity-80">
              Evaluated over a rolling sliding window of {status?.samples_in_window ?? 0} frames (window capacity: {status?.window_size ?? 50})
            </div>
          </div>
        </div>

        {status?.is_degraded && (
          <a
            href="/adaptation"
            className="px-4 py-2 bg-rose-600 hover:bg-rose-500 text-white rounded-xl text-xs font-semibold shadow-md transition text-center"
          >
            Trigger Adaptation Pipeline
          </a>
        )}
      </div>

      {/* Rolling Metrics Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        {/* Rolling Confidence */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-2">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>Rolling Average Confidence</span>
            <Activity className="w-4 h-4 text-brand-400" />
          </div>
          <div className={`text-2xl font-bold font-mono ${metrics.avg_confidence < minConfidence ? 'text-rose-400' : 'text-emerald-400'}`}>
            {(metrics.avg_confidence * 100).toFixed(1)}%
          </div>
          <div className="text-[11px] text-slate-400 flex justify-between">
            <span>Degradation Floor:</span>
            <span className="font-mono text-slate-300 font-bold">&lt; {(minConfidence * 100).toFixed(0)}%</span>
          </div>
        </div>

        {/* Rolling Entropy */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-2">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>Mean Shannon Entropy (Uncertainty)</span>
            <AlertTriangle className="w-4 h-4 text-amber-400" />
          </div>
          <div className={`text-2xl font-bold font-mono ${metrics.avg_entropy > maxEntropy ? 'text-rose-400' : 'text-slate-200'}`}>
            {metrics.avg_entropy.toFixed(2)} bits
          </div>
          <div className="text-[11px] text-slate-400 flex justify-between">
            <span>Degradation Ceiling:</span>
            <span className="font-mono text-slate-300 font-bold">&gt; {maxEntropy.toFixed(2)} b</span>
          </div>
        </div>

        {/* Rolling Margin */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-2">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>Top-1 / Top-2 Margin Gap</span>
            <Gauge className="w-4 h-4 text-emerald-400" />
          </div>
          <div className={`text-2xl font-bold font-mono ${metrics.avg_margin < minMargin ? 'text-rose-400' : 'text-emerald-400'}`}>
            {metrics.avg_margin.toFixed(2)}
          </div>
          <div className="text-[11px] text-slate-400 flex justify-between">
            <span>Degradation Floor:</span>
            <span className="font-mono text-slate-300 font-bold">&lt; {minMargin.toFixed(2)}</span>
          </div>
        </div>
      </div>

      {/* Threshold Configuration Form & Alert Log */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Threshold Configuration */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <h2 className="text-sm font-semibold text-slate-200 flex items-center space-x-2">
              <Settings2 className="w-4 h-4 text-brand-400" />
              <span>Configurable Degradation Rules</span>
            </h2>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-400">
              Admin Protected
            </span>
          </div>

          <form onSubmit={handleSaveThresholds} className="space-y-4 text-xs">
            <div className="space-y-1">
              <label className="text-slate-300 font-medium">Minimum Confidence Threshold (0.1 - 0.95)</label>
              <input
                type="number" step="0.05" min="0.1" max="0.95"
                value={minConfidence}
                onChange={(e) => setMinConfidence(Number(e.target.value))}
                className="w-full bg-slate-950 border border-slate-700 text-slate-200 rounded-lg p-2 font-mono"
              />
              <p className="text-[11px] text-slate-500">Triggers alert if rolling average confidence drops below this value.</p>
            </div>

            <div className="space-y-1">
              <label className="text-slate-300 font-medium">Maximum Shannon Entropy Threshold (bits)</label>
              <input
                type="number" step="0.05" min="0.5" max="3.5"
                value={maxEntropy}
                onChange={(e) => setMaxEntropy(Number(e.target.value))}
                className="w-full bg-slate-950 border border-slate-700 text-slate-200 rounded-lg p-2 font-mono"
              />
              <p className="text-[11px] text-slate-500">High entropy indicates the model is distributing probability diffusely across classes.</p>
            </div>

            <div className="space-y-1">
              <label className="text-slate-300 font-medium">Minimum Prediction Margin (p_top1 - p_top2)</label>
              <input
                type="number" step="0.05" min="0.05" max="0.8"
                value={minMargin}
                onChange={(e) => setMinMargin(Number(e.target.value))}
                className="w-full bg-slate-950 border border-slate-700 text-slate-200 rounded-lg p-2 font-mono"
              />
              <p className="text-[11px] text-slate-500">Low margins indicate ambiguous decisions between top competing traffic sign classes.</p>
            </div>

            <div className="space-y-1">
              <label className="text-slate-300 font-medium">Sliding Window Capacity (frames)</label>
              <input
                type="number" step="5" min="10" max="200"
                value={windowSize}
                onChange={(e) => setWindowSize(Number(e.target.value))}
                className="w-full bg-slate-950 border border-slate-700 text-slate-200 rounded-lg p-2 font-mono"
              />
            </div>

            {saveMsg && (
              <div className="p-2.5 bg-brand-950/60 rounded-lg border border-brand-800 text-[11px] text-brand-300">
                {saveMsg}
              </div>
            )}

            <button
              type="submit"
              disabled={saving}
              className="w-full py-2 bg-brand-600 hover:bg-brand-500 text-white rounded-lg text-xs font-semibold shadow-md transition"
            >
              {saving ? 'Saving...' : 'Update Degradation Thresholds'}
            </button>
          </form>
        </div>

        {/* Degradation Alert History */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <h2 className="text-sm font-semibold text-slate-200">Historical Degradation Alerts</h2>
            <span className="text-[11px] font-mono text-slate-400">Total: {alerts.length}</span>
          </div>

          <div className="space-y-2.5 max-h-[380px] overflow-y-auto">
            {alerts.length > 0 ? (
              alerts.map((a) => (
                <div key={a.id} className="p-3 bg-slate-950 rounded-lg border border-slate-800 space-y-1.5 text-xs">
                  <div className="flex items-center justify-between font-mono">
                    <span className="text-[11px] text-slate-400">{new Date(a.timestamp).toLocaleString()}</span>
                    <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${a.severity === 'CRITICAL' ? 'bg-rose-950 text-rose-400 border border-rose-800' : 'bg-amber-950 text-amber-400 border border-amber-800'}`}>
                      {a.severity}
                    </span>
                  </div>
                  <div className="text-[11px] text-slate-300 space-y-0.5">
                    {a.reasons && a.reasons.map((r: string, idx: number) => (
                      <div key={idx} className="flex items-center space-x-1.5">
                        <span className="w-1.5 h-1.5 rounded-full bg-rose-400" />
                        <span>{r}</span>
                      </div>
                    ))}
                  </div>
                </div>
              ))
            ) : (
              <div className="p-8 text-center text-slate-500 text-xs font-mono">
                No degradation alerts triggered yet. System operating within nominal limits.
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
