import React, { useState, useEffect } from 'react';
import { 
  BarChart3, RefreshCw, Filter, Layers, ArrowUpRight, CheckCircle2
} from 'lucide-react';
import { 
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell, CartesianGrid 
} from 'recharts';
import { api, getApiBaseUrl } from '../api/client';

export const ProbabilitiesPage: React.FC = () => {
  const [selectedClassId, setSelectedClassId] = useState<number>(14); // Stop
  const [loading, setLoading] = useState<boolean>(false);
  const [predictionData, setPredictionData] = useState<any>(null);
  const [selectedCategory, setSelectedCategory] = useState<string>('All');

  const fetchProbabilities = async (cid: number) => {
    setLoading(true);
    try {
      const resp = await fetch(`${getApiBaseUrl()}/dataset/class_${cid}.png`);
      const blob = await resp.blob();
      const reader = new FileReader();
      reader.onloadend = async () => {
        const b64 = reader.result as string;
        const res = await api.predictJson({
          image_base64: b64,
          source: 'probabilities_lab'
        });
        setPredictionData(res.original_prediction);
        setLoading(false);
      };
      reader.readAsDataURL(blob);
    } catch (err) {
      console.error(err);
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchProbabilities(selectedClassId);
  }, [selectedClassId]);

  const categories = ['All', 'Speed Limit', 'Danger/Warning', 'Mandatory', 'Prohibitory', 'Priority'];

  const filteredProbabilities = (predictionData?.all_probabilities || []).filter((item: any) => {
    if (selectedCategory === 'All') return true;
    if (selectedCategory === 'Speed Limit') return item.class_id <= 8 && item.class_id !== 6;
    if (selectedCategory === 'Mandatory') return item.class_id >= 33 && item.class_id <= 40;
    if (selectedCategory === 'Danger/Warning') return (item.class_id >= 18 && item.class_id <= 31) || item.class_id === 11;
    if (selectedCategory === 'Prohibitory') return [9, 10, 15, 16, 17].includes(item.class_id);
    if (selectedCategory === 'Priority') return [12, 13, 14].includes(item.class_id);
    return true;
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Full Probability Distribution</h1>
          <p className="text-xs text-slate-400 mt-1">
            Complete 43-class GTSRB softmax output vector, top-5 rankings, and Shannon entropy uncertainty breakdown.
          </p>
        </div>

        <div className="flex items-center space-x-3">
          <span className="text-xs text-slate-400">Target Sample:</span>
          <select
            value={selectedClassId}
            onChange={(e) => setSelectedClassId(Number(e.target.value))}
            className="bg-slate-900 border border-slate-700 text-slate-200 rounded-lg px-3 py-1.5 text-xs font-mono"
          >
            <option value={14}>Class 14: Stop Sign</option>
            <option value={13}>Class 13: Yield</option>
            <option value={2}>Class 2: Speed limit (50km/h)</option>
            <option value={17}>Class 17: No entry</option>
            <option value={12}>Class 12: Priority road</option>
            <option value={25}>Class 25: Road work</option>
            <option value={38}>Class 38: Keep right</option>
          </select>
        </div>
      </div>

      {/* Top 5 Highlight Grid */}
      {predictionData && (
        <div className="grid grid-cols-1 sm:grid-cols-5 gap-3">
          {predictionData.top5.map((item: any, idx: number) => (
            <div
              key={idx}
              className={`p-4 rounded-xl border space-y-2 shadow-lg transition ${
                idx === 0
                  ? 'bg-brand-950/40 border-brand-500/80 shadow-brand-500/10'
                  : 'bg-slate-900 border-slate-800'
              }`}
            >
              <div className="flex items-center justify-between text-xs font-mono">
                <span className={idx === 0 ? 'text-brand-300 font-bold' : 'text-slate-500'}>
                  #{idx + 1} Rank
                </span>
                <span className={`font-bold ${idx === 0 ? 'text-brand-400' : 'text-slate-300'}`}>
                  {item.percentage}%
                </span>
              </div>
              <div className="text-xs font-semibold text-white truncate" title={item.class_name}>
                {item.class_name}
              </div>
              <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden">
                <div
                  className={`h-full rounded-full ${idx === 0 ? 'bg-brand-500' : 'bg-slate-600'}`}
                  style={{ width: `${item.percentage}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Interactive 43-Class Bar Chart */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-800 pb-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-200">Softmax Output Vector (All 43 GTSRB Classes)</h2>
            <p className="text-xs text-slate-400">Hover bars to inspect exact class IDs, full names, and probability values</p>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {categories.map((cat) => (
              <button
                key={cat}
                onClick={() => setSelectedCategory(cat)}
                className={`px-2.5 py-1 rounded text-[11px] font-mono transition ${
                  selectedCategory === cat
                    ? 'bg-brand-600 text-white font-semibold'
                    : 'bg-slate-800 text-slate-400 hover:text-slate-200'
                }`}
              >
                {cat}
              </button>
            ))}
          </div>
        </div>

        <div className="h-80 w-full">
          {filteredProbabilities.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={filteredProbabilities} margin={{ top: 10, right: 10, left: -20, bottom: 30 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="class_id" stroke="#64748b" fontSize={10} tickFormatter={(val) => `C${val}`} />
                <YAxis stroke="#64748b" fontSize={10} domain={[0, 1]} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
                <Tooltip
                  content={({ active, payload }) => {
                    if (active && payload && payload.length) {
                      const data = payload[0].payload;
                      return (
                        <div className="bg-slate-950 border border-slate-800 p-3 rounded-lg shadow-xl text-xs space-y-1">
                          <div className="font-bold text-white">Class #{data.class_id}: {data.class_name}</div>
                          <div className="text-brand-400 font-mono font-bold">
                            Probability: {(data.probability * 100).toFixed(2)}%
                          </div>
                        </div>
                      );
                    }
                    return null;
                  }}
                />
                <Bar dataKey="probability" radius={[4, 4, 0, 0]}>
                  {filteredProbabilities.map((entry: any, index: number) => (
                    <Cell
                      key={`cell-${index}`}
                      fill={entry.class_id === predictionData?.class_id ? '#0c8ee9' : '#334155'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <div className="h-full flex items-center justify-center text-xs text-slate-500 font-mono">
              Loading probabilities...
            </div>
          )}
        </div>

        {/* Uncertainty Summary Strip */}
        {predictionData && (
          <div className="p-3 bg-slate-950/70 rounded-lg border border-slate-800 flex flex-wrap items-center justify-between text-xs font-mono text-slate-300">
            <div>
              Predicted: <strong className="text-white">{predictionData.class_name}</strong> (Cls #{predictionData.class_id})
            </div>
            <div>
              Shannon Entropy: <strong className="text-amber-400">{predictionData.entropy} bits</strong>
            </div>
            <div>
              Margin (p1 - p2): <strong className="text-emerald-400">{predictionData.margin}</strong>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
