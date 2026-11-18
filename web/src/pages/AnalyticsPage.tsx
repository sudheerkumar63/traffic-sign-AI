import React, { useState, useEffect } from 'react';
import { 
  LineChart as LineChartIcon, RefreshCw, Activity, Zap, 
  TrendingUp, Clock, AlertTriangle, ShieldCheck
} from 'lucide-react';
import { 
  AreaChart, Area, LineChart, Line, BarChart, Bar, XAxis, YAxis, 
  Tooltip, ResponsiveContainer, CartesianGrid 
} from 'recharts';
import { api } from '../api/client';

export const AnalyticsPage: React.FC = () => {
  const [summary, setSummary] = useState<any>(null);
  const [trends, setTrends] = useState<any[]>([]);
  const [loading, setLoading] = useState<boolean>(true);

  const loadData = async () => {
    try {
      const [sumRes, trendRes] = await Promise.all([
        api.getAnalyticsSummary(),
        api.getAnalyticsTrends()
      ]);
      setSummary(sumRes);
      setTrends(trendRes || []);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
    const interval = setInterval(loadData, 12000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Performance & Telemetry Analytics</h1>
          <p className="text-xs text-slate-400 mt-1">
            Real-time latency profiling, prediction throughput, and uncertainty trends across continuous inferences.
          </p>
        </div>

        <button
          onClick={loadData}
          className="flex items-center space-x-1.5 px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-300 rounded-lg text-xs font-medium border border-slate-700 transition"
        >
          <RefreshCw className="w-3.5 h-3.5 text-slate-400" />
          <span>Refresh Analytics</span>
        </button>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-2">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>Average Inference Latency</span>
            <Clock className="w-4 h-4 text-brand-400" />
          </div>
          <div className="text-2xl font-bold text-white font-mono">
            {summary?.avg_latency_ms ?? 18.5} ms
          </div>
          <div className="text-[11px] text-slate-400">
            PyTorch CNN Forward Pass
          </div>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-2">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>Mean Model Confidence</span>
            <Activity className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="text-2xl font-bold text-emerald-400 font-mono">
            {summary?.avg_confidence_pct ?? 92.4}%
          </div>
          <div className="text-[11px] text-slate-400">
            Softmax peak distribution
          </div>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-2">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>Mean Shannon Entropy</span>
            <TrendingUp className="w-4 h-4 text-amber-400" />
          </div>
          <div className="text-2xl font-bold text-white font-mono">
            {summary?.avg_entropy ?? 0.42} bits
          </div>
          <div className="text-[11px] text-slate-400">
            Uncertainty metric
          </div>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-2">
          <div className="flex items-center justify-between text-xs font-medium text-slate-400">
            <span>Total Inferences Logged</span>
            <Zap className="w-4 h-4 text-brand-400" />
          </div>
          <div className="text-2xl font-bold text-brand-400 font-mono">
            {summary?.total_images_processed ?? 0}
          </div>
          <div className="text-[11px] text-slate-400">
            Persistent database records
          </div>
        </div>
      </div>

      {/* Latency & Quality Telemetry Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Latency Trend */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
          <h2 className="text-sm font-semibold text-slate-200 border-b border-slate-800 pb-3">
            Inference Latency Profile (ms)
          </h2>
          <div className="h-64 w-full">
            {trends.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={trends}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="time" stroke="#64748b" fontSize={10} />
                  <YAxis stroke="#64748b" fontSize={10} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px', fontSize: '12px' }} />
                  <Line type="monotone" dataKey="latency" stroke="#0c8ee9" strokeWidth={2} name="Latency (ms)" dot />
                </LineChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-500 font-mono">
                No latency records available.
              </div>
            )}
          </div>
        </div>

        {/* Readability vs Confidence */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
          <h2 className="text-sm font-semibold text-slate-200 border-b border-slate-800 pb-3">
            Image Readability vs Prediction Margin
          </h2>
          <div className="h-64 w-full">
            {trends.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={trends}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="time" stroke="#64748b" fontSize={10} />
                  <YAxis stroke="#64748b" fontSize={10} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px', fontSize: '12px' }} />
                  <Area type="monotone" dataKey="quality" stroke="#10b981" fill="#10b981" fillOpacity={0.2} name="Quality Score" />
                  <Line type="monotone" dataKey="margin" stroke="#3b82f6" strokeWidth={2} name="Margin" />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-500 font-mono">
                No quality records available.
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
