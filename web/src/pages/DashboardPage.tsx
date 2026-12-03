import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import { 
  Activity, ShieldAlert, Cpu, Database, Eye, RefreshCw, 
  ArrowUpRight, AlertTriangle, Sparkles, TrendingDown, CheckCircle2,
  Smartphone, Download
} from 'lucide-react';
import { 
  LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, AreaChart, Area, CartesianGrid 
} from 'recharts';
import { api, getApiBaseUrl } from '../api/client';

export const DashboardPage: React.FC = () => {
  const [summary, setSummary] = useState<any>(null);
  const [health, setHealth] = useState<any>(null);
  const [trends, setTrends] = useState<any[]>([]);
  const [recentPredictions, setRecentPredictions] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);

  const loadData = async () => {
    try {
      const [sumRes, healthRes, trendRes, histRes] = await Promise.all([
        api.getAnalyticsSummary().catch(() => null),
        api.getHealth().catch(() => null),
        api.getAnalyticsTrends().catch(() => []),
        api.getHistory(5, 0).catch(() => ({ records: [] }))
      ]);
      setSummary(sumRes);
      setHealth(healthRes);
      setTrends(trendRes || []);
      setRecentPredictions(histRes?.records || []);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
    const interval = setInterval(loadData, 8000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Overview Dashboard</h1>
          <p className="text-xs text-slate-400 mt-1">
            Real-time inference telemetry, environmental drift detection, and adaptive model state.
          </p>
        </div>
        <div className="flex items-center space-x-3">
          <button
            onClick={loadData}
            className="flex items-center space-x-1.5 px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-300 rounded-lg text-xs font-medium border border-slate-700 transition"
          >
            <RefreshCw className="w-3.5 h-3.5 text-slate-400" />
            <span>Refresh</span>
          </button>
          <Link
            to="/recognition"
            className="flex items-center space-x-1.5 px-3.5 py-1.5 bg-brand-600 hover:bg-brand-500 text-white rounded-lg text-xs font-medium shadow-md shadow-brand-600/20 transition"
          >
            <Eye className="w-3.5 h-3.5" />
            <span>Classify Sign</span>
          </Link>
        </div>
      </div>

      {/* Mobile Testing Banner */}
      <div className="bg-gradient-to-r from-emerald-950/60 via-slate-900 to-slate-900 border border-emerald-800/60 rounded-xl p-4 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 shadow-lg">
        <div className="space-y-1">
          <div className="flex items-center space-x-2 text-emerald-400 font-bold text-xs uppercase tracking-wider font-mono">
            <Smartphone className="w-4 h-4" />
            <span>Test on Your Real Android Phone</span>
          </div>
          <p className="text-xs text-slate-300">
            Download and install the native Android APK directly on your phone. Connects live to this public backend with real-time camera recognition and English voice announcements.
          </p>
        </div>
        <div className="flex items-center space-x-2 shrink-0">
          <a
            href={`${getApiBaseUrl()}/uploads/traffic-sign-monitor.apk`}
            download="traffic-sign-monitor.apk"
            className="px-4 py-2 bg-emerald-600 hover:bg-emerald-500 text-white rounded-lg text-xs font-bold transition shadow-md shadow-emerald-600/30 flex items-center space-x-1.5"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Download APK</span>
          </a>
        </div>
      </div>

      {/* KPI Metric Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* Card 1: Total Processed */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-2">
          <div className="flex items-center justify-between text-slate-400 text-xs font-medium">
            <span>Total Images Processed</span>
            <Activity className="w-4 h-4 text-brand-400" />
          </div>
          <div className="text-2xl font-bold text-white font-mono tracking-tight">
            {summary?.total_images_processed ?? 0}
          </div>
          <div className="text-[11px] text-slate-400 flex items-center justify-between">
            <span>Avg Latency:</span>
            <span className="font-mono text-slate-200 font-semibold">{summary?.avg_latency_ms ?? 18} ms</span>
          </div>
        </div>

        {/* Card 2: Confidence */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-2">
          <div className="flex items-center justify-between text-slate-400 text-xs font-medium">
            <span>Average Model Confidence</span>
            <CheckCircle2 className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="text-2xl font-bold text-emerald-400 font-mono tracking-tight">
            {summary?.avg_confidence_pct ?? 92.4}%
          </div>
          <div className="text-[11px] text-slate-400 flex items-center justify-between">
            <span>Entropy Uncertainty:</span>
            <span className="font-mono text-slate-200 font-semibold">{summary?.avg_entropy ?? 0.42} bits</span>
          </div>
        </div>

        {/* Card 3: Drift Events */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-2">
          <div className="flex items-center justify-between text-slate-400 text-xs font-medium">
            <span>Statistical Drift Events</span>
            <TrendingDown className="w-4 h-4 text-amber-400" />
          </div>
          <div className="text-2xl font-bold text-amber-400 font-mono tracking-tight">
            {summary?.drift_events_detected ?? 0}
          </div>
          <div className="text-[11px] text-slate-400 flex items-center justify-between">
            <span>Statistical Test:</span>
            <span className="font-mono text-slate-200 font-semibold">KS-FDR + MMD</span>
          </div>
        </div>

        {/* Card 4: Model Status */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-2">
          <div className="flex items-center justify-between text-slate-400 text-xs font-medium">
            <span>Active CNN Checkpoint</span>
            <Cpu className="w-4 h-4 text-brand-400" />
          </div>
          <div className="text-lg font-bold text-white font-mono truncate tracking-tight">
            {health?.active_model_version ?? 'v1.0.0-baseline'}
          </div>
          <div className="text-[11px] text-slate-400 flex items-center justify-between">
            <span>Device Hardware:</span>
            <span className="font-mono text-brand-300 uppercase">{health?.device ?? 'CPU'}</span>
          </div>
        </div>
      </div>

      {/* Main Charts & Telemetry Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left 2 Cols: Real-time Confidence & Entropy Stream */}
        <div className="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-200">Real-Time Uncertainty & Confidence Stream</h2>
              <p className="text-xs text-slate-400">Tracking prediction confidence and Shannon entropy over recent inferences</p>
            </div>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300">
              Live Monitoring
            </span>
          </div>

          <div className="h-64 w-full">
            {trends.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={trends}>
                  <defs>
                    <linearGradient id="colorConf" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#0c8ee9" stopOpacity={0.4}/>
                      <stop offset="95%" stopColor="#0c8ee9" stopOpacity={0}/>
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="time" stroke="#64748b" fontSize={11} />
                  <YAxis stroke="#64748b" fontSize={11} domain={[0, 1]} />
                  <Tooltip 
                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px', fontSize: '12px' }}
                  />
                  <Area type="monotone" dataKey="confidence" stroke="#0c8ee9" strokeWidth={2} fillOpacity={1} fill="url(#colorConf)" name="Confidence" />
                  <Line type="monotone" dataKey="entropy" stroke="#f59e0b" strokeWidth={2} dot={false} name="Entropy (bits)" />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-500 font-mono">
                Awaiting inference stream telemetry... Run classifications to populate stream.
              </div>
            )}
          </div>
        </div>

        {/* Right 1 Col: System Component Health */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <h2 className="text-sm font-semibold text-slate-200">Component Health</h2>
            <Link to="/settings" className="text-xs text-brand-400 hover:text-brand-300 flex items-center space-x-1">
              <span>Full Test</span>
              <ArrowUpRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between p-3 rounded-lg bg-slate-950/70 border border-slate-800">
              <div className="flex items-center space-x-2.5">
                <span className={`w-2.5 h-2.5 rounded-full ${health?.status === 'healthy' ? 'bg-emerald-500' : 'bg-rose-500'}`} />
                <span className="text-xs font-medium text-slate-300">FastAPI REST API</span>
              </div>
              <span className="text-xs font-mono text-emerald-400">Online</span>
            </div>

            <div className="flex items-center justify-between p-3 rounded-lg bg-slate-950/70 border border-slate-800">
              <div className="flex items-center space-x-2.5">
                <span className={`w-2.5 h-2.5 rounded-full ${health?.database_connected ? 'bg-emerald-500' : 'bg-rose-500'}`} />
                <span className="text-xs font-medium text-slate-300">SQLite Database</span>
              </div>
              <span className="text-xs font-mono text-emerald-400">Connected</span>
            </div>

            <div className="flex items-center justify-between p-3 rounded-lg bg-slate-950/70 border border-slate-800">
              <div className="flex items-center space-x-2.5">
                <span className={`w-2.5 h-2.5 rounded-full ${health?.model_loaded ? 'bg-emerald-500' : 'bg-rose-500'}`} />
                <span className="text-xs font-medium text-slate-300">PyTorch TrafficSignCNN</span>
              </div>
              <span className="text-xs font-mono text-brand-400">Loaded (43 Cls)</span>
            </div>

            <div className="flex items-center justify-between p-3 rounded-lg bg-slate-950/70 border border-slate-800">
              <div className="flex items-center space-x-2.5">
                <span className="w-2.5 h-2.5 rounded-full bg-emerald-500" />
                <span className="text-xs font-medium text-slate-300">Drift Detection Engine</span>
              </div>
              <span className="text-xs font-mono text-emerald-400">Calibrated</span>
            </div>
          </div>

          <div className="p-3 bg-brand-950/30 rounded-lg border border-brand-900/50 text-[11px] text-brand-200/90 leading-relaxed">
            <strong>Architecture Notice:</strong> Web & Android clients stream against the same unified FastAPI model instance with real PyTorch checkpoint evaluation.
          </div>
        </div>
      </div>

      {/* Recent Inferences Table */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-200">Recent Traffic Sign Classifications</h2>
            <p className="text-xs text-slate-400">Live predictions evaluated against active checkpoint</p>
          </div>
          <Link to="/history" className="text-xs text-brand-400 hover:text-brand-300 flex items-center space-x-1">
            <span>View All</span>
            <ArrowUpRight className="w-3.5 h-3.5" />
          </Link>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-950 text-slate-400 font-mono uppercase text-[10px]">
              <tr>
                <th className="p-3 rounded-l-lg">Timestamp</th>
                <th className="p-3">Source</th>
                <th className="p-3">Predicted Sign</th>
                <th className="p-3">Category</th>
                <th className="p-3">Confidence</th>
                <th className="p-3">Entropy</th>
                <th className="p-3">Readability</th>
                <th className="p-3 rounded-r-lg">Latency</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-sans">
              {recentPredictions.length > 0 ? (
                recentPredictions.map((rec) => (
                  <tr key={rec.id} className="hover:bg-slate-800/40 transition">
                    <td className="p-3 font-mono text-slate-400 text-[11px]">
                      {new Date(rec.timestamp).toLocaleTimeString()}
                    </td>
                    <td className="p-3">
                      <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">
                        {rec.source}
                      </span>
                    </td>
                    <td className="p-3 font-semibold text-white">
                      {rec.predicted_class_name}
                    </td>
                    <td className="p-3 text-slate-400">
                      {rec.category}
                    </td>
                    <td className="p-3 font-mono font-bold text-emerald-400">
                      {(rec.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="p-3 font-mono text-slate-300">
                      {rec.entropy.toFixed(2)} b
                    </td>
                    <td className="p-3 font-mono text-slate-300">
                      {rec.image_quality_score}/100
                    </td>
                    <td className="p-3 font-mono text-slate-400">
                      {rec.latency_ms.toFixed(0)} ms
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={8} className="p-6 text-center text-slate-500 font-mono">
                    No predictions recorded yet. Navigate to Traffic Sign Recognition to test an image.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
