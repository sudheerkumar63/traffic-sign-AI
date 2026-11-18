import React, { useState, useEffect } from 'react';
import { 
  TrendingDown, RefreshCw, AlertTriangle, ShieldCheck, Activity, 
  Trash2, Play, Info, CheckCircle2, AlertCircle
} from 'lucide-react';
import { 
  LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid 
} from 'recharts';
import { api } from '../api/client';

export const DriftPage: React.FC = () => {
  const [status, setStatus] = useState<any>(null);
  const [history, setHistory] = useState<any[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [evaluating, setEvaluating] = useState<boolean>(false);
  const [evalResult, setEvalResult] = useState<any>(null);

  const loadData = async () => {
    try {
      const [statusRes, historyRes] = await Promise.all([
        api.getDriftStatus(),
        api.getDriftHistory()
      ]);
      setStatus(statusRes);
      setHistory(historyRes || []);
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

  const handleEvaluateNow = async () => {
    setEvaluating(true);
    try {
      const res = await api.evaluateDriftNow();
      setEvalResult(res);
      await loadData();
    } catch (err) {
      console.error(err);
    } finally {
      setEvaluating(false);
    }
  };

  const handleClearBuffer = async () => {
    try {
      await api.resetDriftBuffer();
      await loadData();
    } catch (err) {
      console.error(err);
    }
  };

  const currentEval = evalResult || status?.drift_evaluation;

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Statistical Drift Detection Engine</h1>
          <p className="text-xs text-slate-400 mt-1">
            Two-sample Kolmogorov-Smirnov (KS) test with Benjamini-Hochberg FDR correction and Maximum Mean Discrepancy (MMD) in RKHS.
          </p>
        </div>

        <div className="flex items-center space-x-3">
          <button
            onClick={handleClearBuffer}
            className="flex items-center space-x-1.5 px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-300 rounded-lg text-xs font-medium border border-slate-700 transition"
          >
            <Trash2 className="w-3.5 h-3.5 text-slate-400" />
            <span>Reset Buffer</span>
          </button>
          <button
            onClick={handleEvaluateNow}
            disabled={evaluating}
            className="flex items-center space-x-1.5 px-3.5 py-1.5 bg-brand-600 hover:bg-brand-500 disabled:opacity-50 text-white rounded-lg text-xs font-semibold shadow-md shadow-brand-600/20 transition"
          >
            <Play className={`w-3.5 h-3.5 ${evaluating ? 'animate-spin' : ''}`} />
            <span>Run Statistical Test Now</span>
          </button>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* Card 1: Drift Status */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-2">
          <div className="flex items-center justify-between text-slate-400 text-xs font-medium">
            <span>Overall Drift Verdict</span>
            <TrendingDown className="w-4 h-4 text-amber-400" />
          </div>
          <div className="flex items-center space-x-2">
            <span className={`w-3 h-3 rounded-full ${currentEval?.drift_detected ? 'bg-rose-500 animate-ping' : 'bg-emerald-500'}`} />
            <span className={`text-xl font-bold font-mono ${currentEval?.drift_detected ? 'text-rose-400' : 'text-emerald-400'}`}>
              {currentEval?.drift_detected ? (currentEval?.drift_severity || 'Drift Detected') : 'In-Distribution (Normal)'}
            </span>
          </div>
          <div className="text-[11px] text-slate-400">
            Sample Buffer: <strong className="text-slate-200">{status?.current_buffer_count ?? 0}</strong> / {status?.buffer_max_size ?? 200}
          </div>
        </div>

        {/* Card 2: MMD Metric */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-2">
          <div className="flex items-center justify-between text-slate-400 text-xs font-medium">
            <span>MMD RKHS Divergence</span>
            <Activity className="w-4 h-4 text-brand-400" />
          </div>
          <div className="text-2xl font-bold text-white font-mono">
            {currentEval?.mmd?.value ?? 0.0000}
          </div>
          <div className="text-[11px] text-slate-400 flex justify-between">
            <span>Threshold:</span>
            <span className="font-mono text-slate-300 font-bold">&gt; {currentEval?.mmd?.threshold ?? 0.045}</span>
          </div>
        </div>

        {/* Card 3: KS Drift Ratio */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-2">
          <div className="flex items-center justify-between text-slate-400 text-xs font-medium">
            <span>KS-FDR Shifted Dimensions</span>
            <TrendingDown className="w-4 h-4 text-brand-400" />
          </div>
          <div className="text-2xl font-bold text-white font-mono">
            {currentEval?.ks_test?.drift_percentage ?? 0.0}%
          </div>
          <div className="text-[11px] text-slate-400 flex justify-between">
            <span>Signif. Dimensions:</span>
            <span className="font-mono text-slate-300 font-bold">
              {currentEval?.ks_test?.drifted_dimensions_count ?? 0} / {currentEval?.ks_test?.num_dimensions ?? 128}
            </span>
          </div>
        </div>

        {/* Card 4: Reference Features */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-2">
          <div className="flex items-center justify-between text-slate-400 text-xs font-medium">
            <span>Reference Embedding Store</span>
            <ShieldCheck className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="text-lg font-bold text-emerald-400 font-mono">
            {status?.reference_initialized ? 'Initialized & Active' : 'Not Loaded'}
          </div>
          <div className="text-[11px] text-slate-400 flex justify-between">
            <span>Clean Baseline Embeddings:</span>
            <span className="font-mono text-slate-200 font-bold">{status?.reference_samples_count ?? 43} (128-d)</span>
          </div>
        </div>
      </div>

      {/* Main Drift History Chart */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-200">Historical MMD Divergence Trend</h2>
            <p className="text-xs text-slate-400">Tracking multivariate Maximum Mean Discrepancy against configured alarm threshold</p>
          </div>
          <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300">
            Telemetry Archive
          </span>
        </div>

        <div className="h-64 w-full">
          {history.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={[...history].reverse()}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis 
                  dataKey="timestamp" 
                  stroke="#64748b" 
                  fontSize={10} 
                  tickFormatter={(val) => new Date(val).toLocaleTimeString()} 
                />
                <YAxis stroke="#64748b" fontSize={10} />
                <Tooltip 
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px', fontSize: '12px' }}
                />
                <Line type="monotone" dataKey="mmd_value" stroke="#0c8ee9" strokeWidth={2} name="MMD Value" dot />
                <Line type="monotone" dataKey="ks_drift_ratio" stroke="#f59e0b" strokeWidth={1.5} name="KS Drift Ratio" />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="h-full flex items-center justify-center text-xs text-slate-500 font-mono">
              No historical drift evaluations logged yet. Click "Run Statistical Test Now" to record entry.
            </div>
          )}
        </div>
      </div>

      {/* Statistical Methodology & Limitations (Requirement 7) */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-3">
        <div className="flex items-center space-x-2 border-b border-slate-800 pb-3">
          <Info className="w-4 h-4 text-brand-400" />
          <h2 className="text-sm font-semibold text-slate-200">Statistical Implementation & Dual-Hypothesis Limitations</h2>
        </div>

        <div className="text-xs text-slate-300 leading-relaxed space-y-2">
          <p>
            <strong>Dual Testing Architecture:</strong> To prevent univariate false positives, the system couples a marginal Kolmogorov-Smirnov test with a multivariate Maximum Mean Discrepancy test:
          </p>
          <ul className="list-disc list-inside space-y-1 text-slate-400 text-[11px]">
            <li>
              <strong>1D Kolmogorov-Smirnov Test:</strong> Evaluates marginal empirical cumulative distributions along each of the 128 latent CNN feature dimensions. False discovery rates are strictly controlled via Benjamini-Hochberg adjustment (<span className="font-mono text-brand-300">alpha = 0.05</span>).
            </li>
            <li>
              <strong>Multivariate MMD (RKHS):</strong> Computes non-parametric kernel divergence <span className="font-mono text-brand-300">MMD²(P, Q)</span> using a Radial Basis Function (RBF) kernel with median distance bandwidth calibration. Captures inter-feature correlations missed by 1D marginal tests.
            </li>
            <li>
              <strong>Methodological Limitation:</strong> A single 1D KS test failure does NOT constitute multivariate drift proof, as marginal shifts can occur due to class distribution variation without domain degradation. An alert is only raised when MMD divergence exceeds threshold or &gt;20% of dimensions shift simultaneously.
            </li>
          </ul>
        </div>
      </div>
    </div>
  );
};
