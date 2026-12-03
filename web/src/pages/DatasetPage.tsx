import React, { useState, useEffect } from 'react';
import { 
  Database, RefreshCw, Filter, Layers, Folder, Image as ImageIcon
} from 'lucide-react';
import { api, getApiBaseUrl } from '../api/client';

export const DatasetPage: React.FC = () => {
  const [classes, setClasses] = useState<any[]>([]);
  const [stats, setStats] = useState<any>(null);
  const [selectedCategory, setSelectedCategory] = useState<string>('All');
  const [loading, setLoading] = useState<boolean>(true);

  const loadDataset = async () => {
    try {
      const [clsRes, statsRes] = await Promise.all([
        api.getClasses(),
        api.getDatasetStats()
      ]);
      setClasses(clsRes || []);
      setStats(statsRes || null);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDataset();
  }, []);

  const categories = ['All', 'Speed Limit', 'Danger/Warning', 'Mandatory', 'Prohibitory', 'Yield/Priority', 'Derestriction'];

  const filteredClasses = classes.filter((c) => {
    if (selectedCategory === 'All') return true;
    return c.category === selectedCategory;
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">GTSRB Dataset & Taxonomy Browser</h1>
          <p className="text-xs text-slate-400 mt-1">
            German Traffic Sign Recognition Benchmark (GTSRB) 43-class taxonomy, canonical reference graphics, and evaluation suites.
          </p>
        </div>

        <button
          onClick={loadDataset}
          className="flex items-center space-x-1.5 px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-300 rounded-lg text-xs font-medium border border-slate-700 transition"
        >
          <RefreshCw className="w-3.5 h-3.5 text-slate-400" />
          <span>Refresh Catalog</span>
        </button>
      </div>

      {/* Official GTSRB Benchmark Verification Banner */}
      {stats?.official_gtsrb && (
        <div className={`p-4 rounded-xl border ${
          stats.official_gtsrb.verified 
            ? 'bg-emerald-950/30 border-emerald-800/60' 
            : 'bg-amber-950/20 border-amber-800/50'
        } shadow-lg space-y-3`}>
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-2.5">
              <div className={`w-3 h-3 rounded-full ${
                stats.official_gtsrb.verified ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
              }`} />
              <h3 className="text-sm font-bold text-white tracking-tight">
                {stats.official_gtsrb.verified ? 'Official GTSRB Benchmark: Verified & Active' : 'Official GTSRB Benchmark: Sync In Progress'}
              </h3>
            </div>
            <span className={`text-[10px] font-mono px-2 py-0.5 rounded border uppercase font-semibold ${
              stats.official_gtsrb.verified 
                ? 'bg-emerald-900/60 text-emerald-300 border-emerald-700/80' 
                : 'bg-amber-900/60 text-amber-300 border-amber-700/80'
            }`}>
              {stats.official_gtsrb.verified ? 'Complete Official Dataset' : 'Partial / Verifying'}
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-1">
            <div className="p-2.5 bg-slate-900/80 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-400 font-mono block">Training Set</span>
              <span className="text-base font-bold text-white font-mono">
                {stats.official_gtsrb.training_set?.total_images?.toLocaleString() ?? 0}
              </span>
              <span className="text-[10px] text-slate-400 ml-1">PPM images</span>
            </div>
            <div className="p-2.5 bg-slate-900/80 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-400 font-mono block">Final Test Set</span>
              <span className="text-base font-bold text-white font-mono">
                {stats.official_gtsrb.test_set?.total_images?.toLocaleString() ?? 0}
              </span>
              <span className="text-[10px] text-slate-400 ml-1">labeled images</span>
            </div>
            <div className="p-2.5 bg-slate-900/80 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-400 font-mono block">Total Benchmark</span>
              <span className="text-base font-bold text-emerald-400 font-mono">
                {stats.official_gtsrb.total_dataset_images?.toLocaleString() ?? 0}
              </span>
              <span className="text-[10px] text-slate-400 ml-1">total images</span>
            </div>
            <div className="p-2.5 bg-slate-900/80 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-400 font-mono block">Classes & Split</span>
              <span className="text-base font-bold text-white font-mono">
                {stats.official_gtsrb.training_set?.classes_verified ?? 0} / 43
              </span>
              <span className="text-[10px] text-brand-400 ml-1">
                ({stats.official_gtsrb.train_test_split_ratio?.training_percentage ?? 0}% train)
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Dataset Suites Stats Cards */}
      {stats && (
        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-3">
          {Object.entries(stats.suites || {}).map(([suite, count]: [string, any]) => (
            <div key={suite} className="p-3 bg-slate-900 border border-slate-800 rounded-xl space-y-1">
              <span className="text-[10px] font-mono uppercase text-slate-400 truncate block">
                {suite}
              </span>
              <div className="text-lg font-bold text-white font-mono">{count}</div>
              <span className="text-[10px] text-brand-400 font-mono">images</span>
            </div>
          ))}
        </div>
      )}

      {/* Category Filter Pills */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 shadow-lg flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center space-x-2">
          <Filter className="w-4 h-4 text-slate-400" />
          <span className="text-xs font-semibold text-slate-300">Filter by Sign Category:</span>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {categories.map((cat) => (
            <button
              key={cat}
              onClick={() => setSelectedCategory(cat)}
              className={`px-3 py-1 rounded-lg text-xs font-medium transition ${
                selectedCategory === cat
                  ? 'bg-brand-600 text-white shadow-md shadow-brand-600/20 font-semibold'
                  : 'bg-slate-800 text-slate-400 hover:text-slate-200'
              }`}
            >
              {cat}
            </button>
          ))}
        </div>
      </div>

      {/* 43 Classes Visual Grid */}
      <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-4">
        {filteredClasses.map((c) => (
          <div
            key={c.class_id}
            className="p-3.5 bg-slate-900 border border-slate-800 rounded-xl space-y-3 hover:border-brand-500/60 transition shadow-lg group flex flex-col justify-between"
          >
            <div className="flex justify-between items-center text-[10px] font-mono">
              <span className="text-brand-300 font-bold bg-brand-950/80 px-1.5 py-0.5 rounded border border-brand-800/60">
                #{c.class_id}
              </span>
              <span className="text-slate-500 uppercase truncate max-w-[80px]">
                {c.category}
              </span>
            </div>

            <div className="h-28 bg-slate-950 rounded-lg border border-slate-800/80 flex items-center justify-center p-2 group-hover:scale-105 transition-transform overflow-hidden">
              <img
                src={`${getApiBaseUrl()}${c.thumbnail_url}`}
                alt={c.name}
                className="max-h-24 max-w-full object-contain drop-shadow"
                loading="lazy"
                onError={(e) => {
                  // Fallback placeholder
                  (e.target as any).src = `https://placehold.co/100x100/1e293b/94a3b8?text=Cls+${c.class_id}`;
                }}
              />
            </div>

            <div className="text-xs font-semibold text-white tracking-tight leading-tight line-clamp-2 h-8" title={c.name}>
              {c.name}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
