import React, { useState } from 'react';
import { 
  Sliders, CloudRain, CloudFog, Sun, FastForward, Moon, 
  Volume2, Sparkles, RefreshCw, AlertTriangle, ArrowRight, CheckCircle2, Shield
} from 'lucide-react';
import { api, getApiBaseUrl } from '../api/client';

const PRESETS = [
  { id: 'clear', name: 'Clear Weather', icon: Sun },
  { id: 'heavy_rain', name: 'Heavy Rainstorm', icon: CloudRain },
  { id: 'dense_fog', name: 'Dense Morning Fog', icon: CloudFog },
  { id: 'night_low_light', name: 'Night / Low Light', icon: Moon },
  { id: 'headlight_glare', name: 'Headlight Glare', icon: Sun },
  { id: 'motion_blur', name: 'Motion Blur', icon: FastForward }
];

export const SimulatorPage: React.FC = () => {
  const [selectedPreset, setSelectedPreset] = useState<string>('heavy_rain');
  const [rain, setRain] = useState<number>(0.7);
  const [fog, setFog] = useState<number>(0.2);
  const [glare, setGlare] = useState<number>(0.0);
  const [motionBlur, setMotionBlur] = useState<number>(0.1);
  const [brightness, setBrightness] = useState<number>(-20);
  const [contrast, setContrast] = useState<number>(0.8);
  const [noise, setNoise] = useState<number>(0.3);
  const [jpegQuality, setJpegQuality] = useState<number>(75);

  const [inputClassId, setInputClassId] = useState<number>(14); // Stop Sign
  const [loading, setLoading] = useState<boolean>(false);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const applyPreset = (presetId: string) => {
    setSelectedPreset(presetId);
    if (presetId === 'clear') {
      setRain(0); setFog(0); setGlare(0); setMotionBlur(0); setBrightness(0); setContrast(1.0); setNoise(0); setJpegQuality(95);
    } else if (presetId === 'heavy_rain') {
      setRain(0.85); setFog(0.35); setGlare(0.1); setMotionBlur(0.25); setBrightness(-25); setContrast(0.75); setNoise(0.4); setJpegQuality(70);
    } else if (presetId === 'dense_fog') {
      setRain(0); setFog(0.85); setGlare(0.15); setMotionBlur(0.1); setBrightness(15); setContrast(0.45); setNoise(0.2); setJpegQuality(75);
    } else if (presetId === 'night_low_light') {
      setRain(0); setFog(0.1); setGlare(0); setMotionBlur(0.35); setBrightness(-80); setContrast(0.65); setNoise(0.65); setJpegQuality(60);
    } else if (presetId === 'headlight_glare') {
      setRain(0); setFog(0.15); setGlare(0.9); setMotionBlur(0.15); setBrightness(35); setContrast(1.3); setNoise(0.2); setJpegQuality(80);
    } else if (presetId === 'motion_blur') {
      setRain(0); setFog(0); setGlare(0); setMotionBlur(0.85); setBrightness(0); setContrast(0.9); setNoise(0.1); setJpegQuality(80);
    }
  };

  const runSimulation = async () => {
    setLoading(true);
    setError(null);
    try {
      // Fetch clean benchmark thumbnail
      const resp = await fetch(`${getApiBaseUrl()}/dataset/class_${inputClassId}.png`);
      const blob = await resp.blob();
      const reader = new FileReader();
      
      reader.onloadend = async () => {
        const base64data = reader.result as string;
        try {
          const simRes = await api.simulateDrift({
            image_base64: base64data,
            preset: selectedPreset,
            rain,
            fog,
            glare,
            motion_blur: motionBlur,
            brightness,
            contrast,
            noise,
            jpeg_quality: jpegQuality
          });
          setResult(simRes);
        } catch (e: any) {
          setError(e.message || 'Simulation execution failed');
        } finally {
          setLoading(false);
        }
      };
      reader.readAsDataURL(blob);
    } catch (err: any) {
      setError(err.message || 'Failed to fetch base image');
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white tracking-tight">Environmental Drift Simulator</h1>
        <p className="text-xs text-slate-400 mt-1">
          Apply calibrated physical optical and atmospheric corruptions to evaluate CNN vulnerability and feature distribution drift.
        </p>
      </div>

      {/* Preset Buttons */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
        {PRESETS.map((p) => {
          const Icon = p.icon;
          const isSelected = selectedPreset === p.id;
          return (
            <button
              key={p.id}
              onClick={() => applyPreset(p.id)}
              className={`p-3 rounded-xl border text-xs font-semibold flex flex-col items-center space-y-2 transition ${
                isSelected
                  ? 'bg-brand-600 text-white border-brand-500 shadow-md shadow-brand-600/30'
                  : 'bg-slate-900 border-slate-800 text-slate-300 hover:bg-slate-800'
              }`}
            >
              <Icon className="w-5 h-5" />
              <span>{p.name}</span>
            </button>
          );
        })}
      </div>

      {/* Sliders & Parameter Configuration */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <h2 className="text-sm font-semibold text-slate-200">Atmospheric & Sensor Controls</h2>
            <div className="flex items-center space-x-2">
              <span className="text-xs text-slate-400">Target Sign:</span>
              <select
                value={inputClassId}
                onChange={(e) => setInputClassId(Number(e.target.value))}
                className="bg-slate-950 border border-slate-700 text-slate-200 rounded px-2.5 py-1 text-xs font-mono"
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

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
            {/* Rain */}
            <div className="space-y-1">
              <div className="flex justify-between font-mono">
                <span className="text-slate-300">Rain Intensity</span>
                <span className="text-brand-400 font-bold">{(rain * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range" min="0" max="1" step="0.05" value={rain}
                onChange={(e) => { setRain(Number(e.target.value)); setSelectedPreset('custom'); }}
                className="w-full accent-brand-500"
              />
            </div>

            {/* Fog */}
            <div className="space-y-1">
              <div className="flex justify-between font-mono">
                <span className="text-slate-300">Fog / Atmospheric Haze</span>
                <span className="text-brand-400 font-bold">{(fog * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range" min="0" max="1" step="0.05" value={fog}
                onChange={(e) => { setFog(Number(e.target.value)); setSelectedPreset('custom'); }}
                className="w-full accent-brand-500"
              />
            </div>

            {/* Motion Blur */}
            <div className="space-y-1">
              <div className="flex justify-between font-mono">
                <span className="text-slate-300">Vehicle Motion Blur</span>
                <span className="text-brand-400 font-bold">{(motionBlur * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range" min="0" max="1" step="0.05" value={motionBlur}
                onChange={(e) => { setMotionBlur(Number(e.target.value)); setSelectedPreset('custom'); }}
                className="w-full accent-brand-500"
              />
            </div>

            {/* Glare */}
            <div className="space-y-1">
              <div className="flex justify-between font-mono">
                <span className="text-slate-300">Headlight / Sun Glare</span>
                <span className="text-brand-400 font-bold">{(glare * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range" min="0" max="1" step="0.05" value={glare}
                onChange={(e) => { setGlare(Number(e.target.value)); setSelectedPreset('custom'); }}
                className="w-full accent-brand-500"
              />
            </div>

            {/* Brightness */}
            <div className="space-y-1">
              <div className="flex justify-between font-mono">
                <span className="text-slate-300">Luminance (Day / Night)</span>
                <span className="text-brand-400 font-bold">{brightness > 0 ? `+${brightness}` : brightness}</span>
              </div>
              <input
                type="range" min="-100" max="60" step="5" value={brightness}
                onChange={(e) => { setBrightness(Number(e.target.value)); setSelectedPreset('custom'); }}
                className="w-full accent-brand-500"
              />
            </div>

            {/* Noise */}
            <div className="space-y-1">
              <div className="flex justify-between font-mono">
                <span className="text-slate-300">Sensor Noise (ISO)</span>
                <span className="text-brand-400 font-bold">{(noise * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range" min="0" max="1" step="0.05" value={noise}
                onChange={(e) => { setNoise(Number(e.target.value)); setSelectedPreset('custom'); }}
                className="w-full accent-brand-500"
              />
            </div>
          </div>

          <div className="pt-2">
            <button
              onClick={runSimulation}
              disabled={loading}
              className="w-full py-2.5 px-4 bg-brand-600 hover:bg-brand-500 text-white rounded-xl text-xs font-semibold shadow-md shadow-brand-600/20 transition flex items-center justify-center space-x-2"
            >
              {loading ? (
                <>
                  <RefreshCw className="w-4 h-4 animate-spin" />
                  <span>Synthesizing Corruptions & Evaluating Drift...</span>
                </>
              ) : (
                <>
                  <Sliders className="w-4 h-4" />
                  <span>Simulate Environmental Drift & Compare Inference</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Diagnostic Guide */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-3 text-xs text-slate-400">
          <h3 className="text-sm font-semibold text-slate-200 border-b border-slate-800 pb-2">
            Degradation Physics
          </h3>
          <p className="leading-relaxed">
            The simulator modifies actual raw pixels using OpenCV filters implementing:
          </p>
          <ul className="list-disc list-inside space-y-1 text-slate-300 text-[11px]">
            <li><strong>Koschmieder fog equation:</strong> attenuation and ambient airlight scattering.</li>
            <li><strong>Directional velocity kernels:</strong> PSF convolution mimicking high-speed motion blur.</li>
            <li><strong>Radial glare bloom:</strong> high-beam oncoming headlights.</li>
            <li><strong>Precipitation streaks:</strong> angled translucent raindrops.</li>
          </ul>
          <div className="p-3 bg-amber-950/30 rounded-lg border border-amber-900/50 text-amber-200/90 text-[11px]">
            Embeddings generated by corrupted inputs are automatically piped into the <strong>Drift Detector</strong> buffer.
          </div>
        </div>
      </div>

      {/* Comparative Simulation Output */}
      {result && (
        <div className="space-y-6 pt-2">
          <div className="flex items-center justify-between border-b border-slate-800 pb-2">
            <h2 className="text-base font-bold text-white tracking-tight flex items-center space-x-2">
              <span>Original Clean Sign vs Corrupted Sign Drift Impact</span>
            </h2>
            <div className="text-xs font-mono text-slate-400">
              Embedding L2 Drift: <strong className="text-amber-400">{result.degradation_impact.feature_l2_drift}</strong>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* Clean Original */}
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
              <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                <span className="text-xs font-semibold text-emerald-400 font-mono">Original Baseline (Clear)</span>
                <span className="text-xs font-mono font-bold text-slate-300">
                  {(result.original_prediction.confidence * 100).toFixed(1)}% Conf
                </span>
              </div>
              <div className="flex justify-center p-4 bg-slate-950 rounded-xl border border-slate-800 h-44 items-center">
                <img
                  src={`data:image/jpeg;base64,${result.original_image_base64}`}
                  alt="Original Sign"
                  className="max-h-36 object-contain rounded-lg"
                />
              </div>
              <div className="text-xs space-y-1">
                <div className="font-bold text-white text-sm">{result.original_prediction.class_name}</div>
                <div className="text-slate-400 font-mono flex justify-between">
                  <span>Entropy: {result.original_prediction.entropy} bits</span>
                  <span>Margin: {result.original_prediction.margin}</span>
                </div>
              </div>
            </div>

            {/* Drift Corrupted */}
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
              <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                <span className="text-xs font-semibold text-rose-400 font-mono">Corrupted Image (Drifted)</span>
                <span className="text-xs font-mono font-bold text-rose-400">
                  {(result.modified_prediction.confidence * 100).toFixed(1)}% Conf
                </span>
              </div>
              <div className="flex justify-center p-4 bg-slate-950 rounded-xl border border-slate-800 h-44 items-center">
                <img
                  src={`data:image/jpeg;base64,${result.modified_image_base64}`}
                  alt="Corrupted Sign"
                  className="max-h-36 object-contain rounded-lg border border-rose-500/40"
                />
              </div>
              <div className="text-xs space-y-1">
                <div className="font-bold text-white text-sm">{result.modified_prediction.class_name}</div>
                <div className="text-slate-400 font-mono flex justify-between">
                  <span>Entropy: {result.modified_prediction.entropy} bits</span>
                  <span>Margin: {result.modified_prediction.margin}</span>
                </div>
              </div>
            </div>
          </div>

          {/* Degradation Impact Summary Strip */}
          <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 grid grid-cols-2 sm:grid-cols-4 gap-4 text-center">
            <div>
              <div className="text-[10px] uppercase font-mono text-slate-500">Confidence Drop</div>
              <div className="text-lg font-bold text-rose-400 font-mono">
                -{result.degradation_impact.confidence_drop_percentage}%
              </div>
            </div>
            <div>
              <div className="text-[10px] uppercase font-mono text-slate-500">Entropy Uncertainty Increase</div>
              <div className="text-lg font-bold text-amber-400 font-mono">
                +{result.degradation_impact.entropy_increase_bits} bits
              </div>
            </div>
            <div>
              <div className="text-[10px] uppercase font-mono text-slate-500">Margin Reduction</div>
              <div className="text-lg font-bold text-slate-200 font-mono">
                -{result.degradation_impact.margin_reduction}
              </div>
            </div>
            <div>
              <div className="text-[10px] uppercase font-mono text-slate-500">Prediction Shifted</div>
              <div className={`text-lg font-bold font-mono ${result.degradation_impact.class_prediction_shifted ? 'text-rose-400' : 'text-emerald-400'}`}>
                {result.degradation_impact.class_prediction_shifted ? 'YES (Misclassified)' : 'NO (Stable)'}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
