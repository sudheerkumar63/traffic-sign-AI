import React, { useState } from 'react';
import { 
  FlaskConical, Play, RefreshCw, CheckCircle2, AlertTriangle, 
  Layers, ArrowRight, ShieldCheck, Cpu
} from 'lucide-react';
import { api, getApiBaseUrl } from '../api/client';

const EXPERIMENT_CONDITIONS = [
  { id: 'clear', name: 'Clear Weather Baseline', icon: '☀️' },
  { id: 'heavy_rain', name: 'Precipitation Stress (Rain 85%)', icon: '🌧️' },
  { id: 'dense_fog', name: 'Atmospheric Fog (85% Haze)', icon: '🌫️' },
  { id: 'headlight_glare', name: 'Optical Glare (High Beam)', icon: '✨' },
  { id: 'motion_blur', name: 'Kinematic Motion Blur (85%)', icon: '💨' },
  { id: 'night_low_light', name: 'Night / Low Illumination', icon: '🌙' }
];

export const ExperimentsPage: React.FC = () => {
  const [selectedCondition, setSelectedCondition] = useState<string>('heavy_rain');
  const [targetClassId, setTargetClassId] = useState<number>(14); // Stop
  const [running, setRunning] = useState<boolean>(false);
  const [experimentResult, setExperimentResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const runExperiment = async () => {
    setRunning(true);
    setError(null);
    try {
      // 1. Fetch clean benchmark sample
      const resp = await fetch(`${getApiBaseUrl()}/dataset/class_${targetClassId}.png`);
      const blob = await resp.blob();
      const reader = new FileReader();

      reader.onloadend = async () => {
        const base64data = reader.result as string;
        try {
          const simRes = await api.simulateDrift({
            image_base64: base64data,
            preset: selectedCondition
          });
          setExperimentResult(simRes);
        } catch (e: any) {
          setError(e.message || 'Experiment run failed');
        } finally {
          setRunning(false);
        }
      };
      reader.readAsDataURL(blob);
    } catch (err: any) {
      setError(err.message);
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Environmental Drift Experiments</h1>
          <p className="text-xs text-slate-400 mt-1">
            Conduct controlled A/B stress tests measuring model confidence drop, entropy increase, and decision margin reduction across atmospheric corruptions.
          </p>
        </div>

        <button
          onClick={runExperiment}
          disabled={running}
          className="flex items-center space-x-1.5 px-4 py-2 bg-brand-600 hover:bg-brand-500 disabled:opacity-50 text-white rounded-xl text-xs font-semibold shadow-md shadow-brand-600/20 transition"
        >
          <Play className={`w-3.5 h-3.5 ${running ? 'animate-spin' : ''}`} />
          <span>Execute Stress Test</span>
        </button>
      </div>

      {/* Experiment Controls */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
          <h2 className="text-sm font-semibold text-slate-200 border-b border-slate-800 pb-3">
            1. Select Environmental Perturbation Protocol
          </h2>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
            {EXPERIMENT_CONDITIONS.map((cond) => (
              <button
                key={cond.id}
                onClick={() => setSelectedCondition(cond.id)}
                className={`p-3.5 rounded-xl border text-left flex items-center space-x-3 transition ${
                  selectedCondition === cond.id
                    ? 'bg-brand-600 text-white border-brand-500 shadow-md font-semibold'
                    : 'bg-slate-950/70 border-slate-800 text-slate-300 hover:bg-slate-800'
                }`}
              >
                <span className="text-xl">{cond.icon}</span>
                <span className="truncate">{cond.name}</span>
              </button>
            ))}
          </div>

          <div className="pt-2 flex items-center justify-between border-t border-slate-800">
            <span className="text-xs text-slate-400">Target Traffic Sign Class:</span>
            <select
              value={targetClassId}
              onChange={(e) => setTargetClassId(Number(e.target.value))}
              className="bg-slate-950 border border-slate-700 text-slate-200 rounded-lg px-3 py-1.5 text-xs font-mono"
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

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-3 text-xs text-slate-400">
          <h2 className="text-sm font-semibold text-slate-200 border-b border-slate-800 pb-3">
            Experimental Protocol
          </h2>
          <p className="leading-relaxed">
            This stress test isolates the vulnerability envelope of the active CNN:
          </p>
          <ul className="list-disc list-inside space-y-1.5 text-slate-300 text-[11px]">
            <li><strong>Baseline Forward Pass:</strong> Records undisturbed prediction probabilities on canonical sign.</li>
            <li><strong>Corruption Kernel:</strong> Synthesizes real optical corruption using OpenCV/Pillow pipelines.</li>
            <li><strong>Drift Extraction:</strong> Quantifies L2 feature divergence in the 128-dimensional latent space.</li>
          </ul>
        </div>
      </div>

      {error && (
        <div className="p-3 bg-rose-950/40 rounded-xl border border-rose-800/60 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* Experiment Results Grid */}
      {experimentResult && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <h2 className="text-sm font-semibold text-slate-200">
              Comparative Stress Evaluation: Clean Baseline vs {experimentResult.applied_preset.toUpperCase()}
            </h2>
            <span className="text-xs font-mono text-brand-400 font-bold">
              L2 Feature Drift: {experimentResult.degradation_impact.feature_l2_drift}
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="p-4 bg-slate-950 rounded-xl border border-slate-800 space-y-3 text-xs">
              <div className="flex justify-between items-center text-slate-400 font-mono">
                <span>Baseline (Clean Image)</span>
                <span className="font-bold text-emerald-400">{(experimentResult.original_prediction.confidence * 100).toFixed(1)}% Conf</span>
              </div>
              <div className="h-32 flex items-center justify-center bg-slate-900/50 rounded-lg p-2">
                <img src={`data:image/jpeg;base64,${experimentResult.original_image_base64}`} alt="Clean" className="h-full object-contain" />
              </div>
              <div className="font-bold text-white">{experimentResult.original_prediction.class_name}</div>
              <div className="text-slate-400 font-mono text-[11px] flex justify-between">
                <span>Entropy: {experimentResult.original_prediction.entropy} b</span>
                <span>Margin: {experimentResult.original_prediction.margin}</span>
              </div>
            </div>

            <div className="p-4 bg-slate-950 rounded-xl border border-slate-800 space-y-3 text-xs">
              <div className="flex justify-between items-center text-slate-400 font-mono">
                <span>Perturbed (Drift Induced)</span>
                <span className="font-bold text-rose-400">{(experimentResult.modified_prediction.confidence * 100).toFixed(1)}% Conf</span>
              </div>
              <div className="h-32 flex items-center justify-center bg-slate-900/50 rounded-lg p-2">
                <img src={`data:image/jpeg;base64,${experimentResult.modified_image_base64}`} alt="Perturbed" className="h-full object-contain" />
              </div>
              <div className="font-bold text-white">{experimentResult.modified_prediction.class_name}</div>
              <div className="text-slate-400 font-mono text-[11px] flex justify-between">
                <span>Entropy: {experimentResult.modified_prediction.entropy} b</span>
                <span>Margin: {experimentResult.modified_prediction.margin}</span>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 p-3 bg-slate-950/80 rounded-xl border border-slate-800 text-center font-mono text-xs">
            <div>
              <span className="text-[10px] text-slate-500 uppercase block">Confidence Delta</span>
              <span className="text-rose-400 font-bold">-{experimentResult.degradation_impact.confidence_drop_percentage}%</span>
            </div>
            <div>
              <span className="text-[10px] text-slate-500 uppercase block">Entropy Delta</span>
              <span className="text-amber-400 font-bold">+{experimentResult.degradation_impact.entropy_increase_bits} b</span>
            </div>
            <div>
              <span className="text-[10px] text-slate-500 uppercase block">Margin Gap Delta</span>
              <span className="text-slate-200 font-bold">-{experimentResult.degradation_impact.margin_reduction}</span>
            </div>
            <div>
              <span className="text-[10px] text-slate-500 uppercase block">Class Flip</span>
              <span className={`font-bold ${experimentResult.degradation_impact.class_prediction_shifted ? 'text-rose-400' : 'text-emerald-400'}`}>
                {experimentResult.degradation_impact.class_prediction_shifted ? 'FLIPPED' : 'STABLE'}
              </span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
