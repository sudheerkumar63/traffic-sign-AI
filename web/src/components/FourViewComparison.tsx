import React from 'react';
import { 
  AlertTriangle, CheckCircle, ShieldAlert, Sparkles, 
  Layers, ArrowRight, Gauge, Zap, TrendingUp, TrendingDown,
  Clock, CheckCircle2, AlertOctagon, HelpCircle, Eye, Info
} from 'lucide-react';

interface FourViewProps {
  originalImageBase64: string;
  enhancedImageBase64?: string | null;
  enhancedApplied?: boolean;
  pipelineSteps?: string[];
  imageQuality: {
    readability_score: number;
    readability_grade: string;
    warnings: string[];
    insufficient_for_recognition?: boolean;
    reliability_warning?: string | null;
    metrics: {
      blur_laplacian_variance: number;
      blur_status: string;
      noise_sigma: number;
      noise_status: string;
      brightness_mean: number;
      brightness_status: string;
      contrast_std: number;
      contrast_status: string;
      fog_dark_channel: number;
      fog_status: string;
    };
  };
  enhancedQuality?: {
    readability_score: number;
    readability_grade: string;
    warnings: string[];
    metrics: {
      blur_laplacian_variance: number;
      blur_status: string;
      noise_sigma: number;
      noise_status: string;
      brightness_mean: number;
      brightness_status: string;
      contrast_std: number;
      contrast_status: string;
      fog_dark_channel: number;
      fog_status: string;
    };
  } | null;
  originalPrediction: {
    class_id: number;
    class_name: string;
    category?: string;
    confidence: number;
    confidence_percentage?: number;
    entropy: number;
    margin: number;
    inference_time_ms?: number;
    top5: Array<{
      class_id: number;
      class_name: string;
      category?: string;
      probability: number;
      percentage: number;
    }>;
  };
  enhancedPrediction?: {
    class_id: number;
    class_name: string;
    category?: string;
    confidence: number;
    confidence_percentage?: number;
    entropy: number;
    margin: number;
    inference_time_ms?: number;
    top5: Array<{
      class_id: number;
      class_name: string;
      category?: string;
      probability: number;
      percentage: number;
    }>;
  } | null;
  predictionComparison?: {
    status: 'improved' | 'reduced' | 'unchanged';
    improved?: boolean;
    confidence_delta_percentage: number;
    entropy_delta_bits: number;
    margin_delta: number;
    same_class_predicted: boolean;
    flag_notice?: string | null;
    summary: string;
  } | null;
  readabilityWarning?: string | null;
}

export const FourViewComparison: React.FC<FourViewProps> = ({
  originalImageBase64,
  enhancedImageBase64,
  enhancedApplied = true,
  pipelineSteps = [],
  imageQuality,
  enhancedQuality,
  originalPrediction,
  enhancedPrediction,
  predictionComparison,
  readabilityWarning
}) => {
  const isInsufficient = 
    readabilityWarning === 'Image quality insufficient for reliable recognition.' ||
    imageQuality.insufficient_for_recognition ||
    imageQuality.readability_score < 25;

  const isLowConfidence = 
    originalPrediction.confidence < 0.60 || 
    (enhancedPrediction && enhancedPrediction.confidence < 0.60);

  const getScoreColor = (score: number) => {
    if (score >= 70) return 'text-emerald-400 bg-emerald-950/40 border-emerald-800/60';
    if (score >= 45) return 'text-amber-400 bg-amber-950/40 border-amber-800/60';
    return 'text-rose-400 bg-rose-950/40 border-rose-800/60';
  };

  const getDeltaBadge = (delta: number, unit = '', invert = false) => {
    const isPositive = invert ? delta < 0 : delta > 0;
    const isNeutral = Math.abs(delta) < 0.01;
    if (isNeutral) return <span className="text-[10px] text-slate-500 font-mono">0{unit}</span>;
    return (
      <span className={`text-[10px] font-mono font-bold px-1.5 py-0.2 rounded ${
        isPositive ? 'text-emerald-400 bg-emerald-950/60' : 'text-amber-400 bg-amber-950/60'
      }`}>
        {delta > 0 ? '+' : ''}{delta.toFixed(1)}{unit}
      </span>
    );
  };

  return (
    <div className="space-y-6">
      {/* 1. Critical Insufficient Quality Alert Banner */}
      {isInsufficient && (
        <div className="p-4 rounded-xl bg-rose-950/60 border border-rose-700 text-rose-200 flex items-start space-x-3 shadow-xl animate-pulse">
          <AlertOctagon className="w-6 h-6 text-rose-400 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <div className="text-sm font-bold text-rose-300 font-mono tracking-wide">
              Image quality insufficient for reliable recognition.
            </div>
            <p className="text-xs text-rose-200/90 leading-relaxed">
              Optical blur, severe low-light, or extreme atmospheric noise prevents reliable GTSRB feature isolation. Recognition predictions have high uncertainty.
            </p>
          </div>
        </div>
      )}

      {/* 2. Secondary Readability Warning */}
      {!isInsufficient && (imageQuality.readability_score < 50 || readabilityWarning) && (
        <div className="p-4 rounded-xl bg-amber-950/40 border border-amber-800/70 text-amber-200 flex items-start space-x-3 shadow-lg">
          <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
          <div className="text-xs space-y-1">
            <div className="font-semibold text-amber-300">
              Low Image Quality Warning — Readability Impaired ({imageQuality.readability_score}/100)
            </div>
            <p className="text-amber-200/90 leading-relaxed">
              {readabilityWarning || "Optical blur, low illumination or weather artifacts are degrading sign geometry. Model confidence may be compromised."}
            </p>
          </div>
        </div>
      )}

      {/* 3. Uncertainty Warning for Low Confidence */}
      {isLowConfidence && !isInsufficient && (
        <div className="p-3.5 rounded-xl bg-yellow-950/30 border border-yellow-800/60 text-yellow-200 flex items-center space-x-3">
          <HelpCircle className="w-5 h-5 text-yellow-400 shrink-0" />
          <div className="text-xs">
            <span className="font-bold text-yellow-300">Uncertainty Alert: </span>
            <span>Model confidence is below 60%. The traffic sign appearance may be ambiguous, distant, or distorted by environmental noise.</span>
          </div>
        </div>
      )}

      {/* 4. Enhancement Non-Improvement Flag Notice */}
      {predictionComparison && (predictionComparison.status === 'reduced' || !predictionComparison.same_class_predicted || predictionComparison.flag_notice) && (
        <div className="p-4 rounded-xl bg-amber-950/40 border border-amber-700/80 text-amber-200 flex items-start space-x-3 shadow-lg">
          <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
          <div className="text-xs space-y-1">
            <div className="font-bold text-amber-300 uppercase tracking-wide font-mono">
              {!predictionComparison.same_class_predicted 
                ? 'Warning: AI Enhancement Altered Predicted Sign'
                : 'Notice: AI Enhancement Did Not Improve Confidence'}
            </div>
            <p className="text-amber-200/90 leading-relaxed">
              {predictionComparison.flag_notice || (
                !predictionComparison.same_class_predicted
                  ? `Enhancement caused classification shift from #${originalPrediction.class_id} (${originalPrediction.class_name}) to #${enhancedPrediction?.class_id} (${enhancedPrediction?.class_name}). The raw original image features should take precedence.`
                  : `Enhancement reduced model confidence by ${Math.abs(predictionComparison.confidence_delta_percentage).toFixed(1)}%. The original image features provided higher certainty.`
              )}
            </p>
          </div>
        </div>
      )}

      {/* 5. SIDE-BY-SIDE COMPARISON BANNER */}
      {predictionComparison && enhancedPrediction && (
        <div className={`p-4 rounded-xl border flex flex-col md:flex-row md:items-center justify-between gap-4 shadow-lg ${
          predictionComparison.status === 'improved'
            ? 'bg-emerald-950/30 border-emerald-800/60 text-emerald-200'
            : predictionComparison.status === 'reduced'
            ? 'bg-amber-950/30 border-amber-800/60 text-amber-200'
            : 'bg-slate-900 border-slate-800 text-slate-300'
        }`}>
          <div className="flex items-center space-x-3">
            {predictionComparison.status === 'improved' ? (
              <TrendingUp className="w-6 h-6 text-emerald-400 shrink-0" />
            ) : predictionComparison.status === 'reduced' ? (
              <TrendingDown className="w-6 h-6 text-amber-400 shrink-0" />
            ) : (
              <Sparkles className="w-6 h-6 text-brand-400 shrink-0" />
            )}
            <div>
              <div className="text-xs font-bold font-mono uppercase tracking-wider flex items-center space-x-2">
                <span>Dual-Branch Comparison Summary</span>
                <span className={`text-[10px] px-2 py-0.5 rounded font-mono ${
                  predictionComparison.same_class_predicted 
                    ? 'bg-emerald-900/60 text-emerald-300 border border-emerald-700/60'
                    : 'bg-amber-900/60 text-amber-300 border border-amber-700/60'
                }`}>
                  {predictionComparison.same_class_predicted ? 'PREDICTIONS AGREE' : 'PREDICTION DISAGREEMENT (SHIFT)'}
                </span>
              </div>
              <p className="text-xs text-slate-300 mt-1 leading-relaxed">
                {predictionComparison.summary}
              </p>
            </div>
          </div>

          <div className="flex items-center space-x-3 shrink-0">
            <div className="text-right text-xs">
              <div className="text-slate-400 font-mono text-[10px] uppercase">Confidence Delta (Δc)</div>
              <div className={`text-sm font-mono font-bold ${
                predictionComparison.confidence_delta_percentage >= 0 ? 'text-emerald-400' : 'text-amber-400'
              }`}>
                {predictionComparison.confidence_delta_percentage >= 0 ? '+' : ''}
                {predictionComparison.confidence_delta_percentage.toFixed(1)}%
              </div>
            </div>
            <div className={`px-3 py-1.5 rounded-lg text-xs font-mono font-bold border ${
              predictionComparison.status === 'improved'
                ? 'bg-emerald-900/40 text-emerald-300 border-emerald-700/60'
                : predictionComparison.status === 'reduced'
                ? 'bg-amber-900/40 text-amber-300 border-amber-700/60'
                : 'bg-slate-800 text-slate-300 border-slate-700'
            }`}>
              {predictionComparison.status === 'improved' ? 'Enhancement Helped' : predictionComparison.status === 'reduced' ? 'Enhancement Reduced Conf' : 'Neutral Impact'}
            </div>
          </div>
        </div>
      )}

      {/* TWO PRIMARY SEPARATE BRANCHES (Side-by-Side at Identical Size) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">

        {/* =========================================================================
            BRANCH 1: ORIGINAL IMAGE BRANCH (Raw / Unmodified)
            ========================================================================= */}
        <div className="bg-slate-900 border-2 border-slate-700 rounded-2xl p-5 shadow-xl space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <div className="flex items-center space-x-2.5">
              <span className="w-7 h-7 rounded-lg bg-slate-800 text-slate-200 border border-slate-700 flex items-center justify-center text-xs font-mono font-bold">
                1
              </span>
              <div>
                <h3 className="text-sm font-bold text-slate-100 uppercase tracking-wide">
                  Original Image Branch
                </h3>
                <span className="text-[10px] text-slate-400">Exact uploaded image (unmodified source)</span>
              </div>
            </div>
            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700 font-semibold">
              Source Preserved
            </span>
          </div>

          {/* Exact Uploaded Image Container (Fixed H-64 matching Branch 2) */}
          <div className="flex flex-col items-center justify-center p-4 bg-slate-950 rounded-xl border border-slate-800 h-64 w-full">
            <img
              src={`data:image/jpeg;base64,${originalImageBase64}`}
              alt="Original Unmodified Traffic Sign"
              className="max-h-56 max-w-full rounded-lg object-contain shadow-md"
            />
          </div>

          {/* Real CNN Prediction on Original Image */}
          <div className="p-4 rounded-xl bg-slate-950/90 border border-slate-800 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider font-mono">
                Direct CNN Prediction (Original)
              </span>
              <div className="flex items-center space-x-2">
                {originalPrediction.inference_time_ms && (
                  <span className="text-[10px] font-mono text-slate-400 flex items-center space-x-1">
                    <Clock className="w-3 h-3" />
                    <span>{originalPrediction.inference_time_ms} ms</span>
                  </span>
                )}
                <span className="text-xs font-mono font-bold text-emerald-400 bg-emerald-950/80 px-2.5 py-0.5 rounded-lg border border-emerald-800/50">
                  {(originalPrediction.confidence * 100).toFixed(1)}% Confidence
                </span>
              </div>
            </div>

            <div className="flex items-start justify-between gap-2">
              <div>
                <div className="text-base font-bold text-white tracking-tight">
                  {originalPrediction.class_name}
                </div>
                <div className="text-xs text-slate-400">
                  Class ID #{originalPrediction.class_id} • {originalPrediction.category || 'General'}
                </div>
              </div>
              <div className="text-right text-xs font-mono space-y-0.5 shrink-0">
                <div className="text-slate-400">Entropy: <span className="text-slate-200 font-bold">{originalPrediction.entropy} bits</span></div>
                <div className="text-slate-400">Margin: <span className="text-slate-200 font-bold">{originalPrediction.margin}</span></div>
              </div>
            </div>

            {/* Top 5 Probability Distribution */}
            <div className="space-y-1.5 pt-2 border-t border-slate-800/80">
              <div className="text-[10px] uppercase font-mono text-slate-500">Top-5 Softmax Distribution (Original):</div>
              {originalPrediction.top5.slice(0, 5).map((item, idx) => (
                <div key={idx} className="flex items-center justify-between text-xs">
                  <span className="text-slate-300 truncate max-w-[200px]">#{item.class_id} {item.class_name}</span>
                  <div className="flex items-center space-x-2">
                    <div className="w-24 bg-slate-800 h-1.5 rounded-full overflow-hidden">
                      <div className="bg-slate-400 h-full rounded-full" style={{ width: `${item.percentage}%` }} />
                    </div>
                    <span className="font-mono text-slate-400 w-11 text-right">{item.percentage.toFixed(1)}%</span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="text-[11px] text-slate-400 bg-slate-950/50 p-3 rounded-lg border border-slate-800/60">
            <strong>Preservation Guarantee:</strong> The original image stream is never modified or artificially boosted. Both predictions derive from the identical trained GTSRB CNN checkpoint.
          </div>
        </div>

        {/* =========================================================================
            BRANCH 2: AI-ENHANCED IMAGE BRANCH (Restored via AI)
            ========================================================================= */}
        <div className="bg-slate-900 border-2 border-brand-600/40 rounded-2xl p-5 shadow-xl space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <div className="flex items-center space-x-2.5">
              <span className="w-7 h-7 rounded-lg bg-brand-900/80 text-brand-300 border border-brand-700/60 flex items-center justify-center text-xs font-mono font-bold">
                2
              </span>
              <div>
                <h3 className="text-sm font-bold text-brand-200 uppercase tracking-wide flex items-center space-x-1.5">
                  <span>AI-Enhanced Image Branch</span>
                  <Sparkles className="w-3.5 h-3.5 text-brand-400" />
                </h3>
                <span className="text-[10px] text-brand-400/80">Restored via Neural RCAB Network & LAB CLAHE</span>
              </div>
            </div>
            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-brand-950 text-brand-300 border border-brand-800 font-semibold">
              AI Restoration
            </span>
          </div>

          {/* AI-Restored Image Container (Fixed H-64 matching Branch 1) */}
          <div className="flex flex-col items-center justify-center p-4 bg-slate-950 rounded-xl border border-brand-500/30 h-64 w-full">
            {enhancedImageBase64 ? (
              <img
                src={`data:image/jpeg;base64,${enhancedImageBase64}`}
                alt="AI-Restored Traffic Sign"
                className="max-h-56 max-w-full rounded-lg object-contain shadow-md border border-brand-500/40"
              />
            ) : (
              <div className="text-center text-xs text-slate-500 p-6 space-y-2">
                <Layers className="w-8 h-8 mx-auto text-slate-600" />
                <p>Restoration branch processing...</p>
              </div>
            )}
          </div>

          {/* Real CNN Prediction on AI-Restored Image */}
          {enhancedPrediction ? (
            <div className="p-4 rounded-xl bg-brand-950/40 border border-brand-900/70 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold text-brand-300 uppercase tracking-wider font-mono flex items-center space-x-1">
                  <span>Same CNN Prediction (Restored)</span>
                </span>
                <div className="flex items-center space-x-2">
                  {enhancedPrediction.inference_time_ms && (
                    <span className="text-[10px] font-mono text-slate-400 flex items-center space-x-1">
                      <Clock className="w-3 h-3" />
                      <span>{enhancedPrediction.inference_time_ms} ms</span>
                    </span>
                  )}
                  <span className="text-xs font-mono font-bold text-brand-300 bg-brand-950 px-2.5 py-0.5 rounded-lg border border-brand-800">
                    {(enhancedPrediction.confidence * 100).toFixed(1)}% Confidence
                  </span>
                </div>
              </div>

              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="text-base font-bold text-white tracking-tight">
                    {enhancedPrediction.class_name}
                  </div>
                  <div className="text-xs text-brand-300/80">
                    Class ID #{enhancedPrediction.class_id} • {enhancedPrediction.category || 'General'}
                  </div>
                </div>
                <div className="text-right text-xs font-mono space-y-0.5 shrink-0">
                  <div className="text-slate-400">Entropy: <span className="text-slate-200 font-bold">{enhancedPrediction.entropy} bits</span></div>
                  <div className="text-slate-400">Margin: <span className="text-slate-200 font-bold">{enhancedPrediction.margin}</span></div>
                </div>
              </div>

              {/* Top 5 Probability Distribution */}
              <div className="space-y-1.5 pt-2 border-t border-brand-900/50">
                <div className="text-[10px] uppercase font-mono text-brand-400">Top-5 Softmax Distribution (Restored):</div>
                {enhancedPrediction.top5.slice(0, 5).map((item, idx) => (
                  <div key={idx} className="flex items-center justify-between text-xs">
                    <span className="text-slate-300 truncate max-w-[200px]">#{item.class_id} {item.class_name}</span>
                    <div className="flex items-center space-x-2">
                      <div className="w-24 bg-slate-800 h-1.5 rounded-full overflow-hidden">
                        <div className="bg-brand-400 h-full rounded-full" style={{ width: `${item.percentage}%` }} />
                      </div>
                      <span className="font-mono text-brand-300 w-11 text-right">{item.percentage.toFixed(1)}%</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="p-4 rounded-xl bg-slate-950/40 border border-slate-800 text-center text-xs text-slate-500">
              Awaiting enhanced prediction...
            </div>
          )}

          {/* Applied Restoration Steps */}
          {pipelineSteps.length > 0 && (
            <div className="text-[11px] text-slate-300 bg-brand-950/20 p-3 rounded-lg border border-brand-900/40 space-y-1">
              <div className="font-semibold text-brand-300 text-[10px] uppercase font-mono">Restoration Pipeline Steps:</div>
              <ul className="list-disc list-inside text-slate-400 space-y-0.5 text-[11px]">
                {pipelineSteps.map((step, idx) => (
                  <li key={idx}>{step}</li>
                ))}
              </ul>
            </div>
          )}
        </div>

      </div>

      {/* VIEW 3: COMPREHENSIVE IMAGE-QUALITY ANALYSIS & BEFORE/AFTER DELTAS */}
      <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-lg space-y-4">
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <div className="flex items-center space-x-2.5">
            <span className="w-7 h-7 rounded-lg bg-amber-900/60 text-amber-300 border border-amber-800/60 flex items-center justify-center text-xs font-mono font-bold">
              3
            </span>
            <div>
              <h3 className="text-sm font-bold text-slate-200">Image Quality Assessment & Comparative Degradation Metrics</h3>
              <span className="text-[10px] text-slate-400">Quantitative optical measurements before and after restoration</span>
            </div>
          </div>
          <div className="flex items-center space-x-2">
            <div className={`px-3 py-1 rounded-full text-xs font-mono font-bold border ${getScoreColor(imageQuality.readability_score)}`}>
              Original: {imageQuality.readability_score}/100
            </div>
            {enhancedQuality && (
              <div className={`px-3 py-1 rounded-full text-xs font-mono font-bold border ${getScoreColor(enhancedQuality.readability_score)}`}>
                Restored: {enhancedQuality.readability_score}/100
              </div>
            )}
          </div>
        </div>

        {/* Comparative Quality Cards (Before vs After with Delta) */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          {/* 1. Blur Laplacian */}
          <div className="bg-slate-950/70 p-3 rounded-xl border border-slate-800 flex flex-col justify-between">
            <div>
              <div className="text-[10px] uppercase font-mono text-slate-500">Laplacian Blur</div>
              <div className="text-sm font-bold text-slate-200 font-mono mt-1">
                {imageQuality.metrics.blur_laplacian_variance}
                {enhancedQuality && (
                  <span className="text-brand-300 font-normal"> → {enhancedQuality.metrics.blur_laplacian_variance}</span>
                )}
              </div>
            </div>
            <div className="mt-2 flex items-center justify-between">
              <span className="text-[10px] text-slate-400">{imageQuality.metrics.blur_status}</span>
              {enhancedQuality && getDeltaBadge(
                enhancedQuality.metrics.blur_laplacian_variance - imageQuality.metrics.blur_laplacian_variance
              )}
            </div>
          </div>

          {/* 2. Noise Sigma */}
          <div className="bg-slate-950/70 p-3 rounded-xl border border-slate-800 flex flex-col justify-between">
            <div>
              <div className="text-[10px] uppercase font-mono text-slate-500">Noise Sigma (σ)</div>
              <div className="text-sm font-bold text-slate-200 font-mono mt-1">
                {imageQuality.metrics.noise_sigma}
                {enhancedQuality && (
                  <span className="text-brand-300 font-normal"> → {enhancedQuality.metrics.noise_sigma}</span>
                )}
              </div>
            </div>
            <div className="mt-2 flex items-center justify-between">
              <span className="text-[10px] text-slate-400">{imageQuality.metrics.noise_status}</span>
              {enhancedQuality && getDeltaBadge(
                imageQuality.metrics.noise_sigma - enhancedQuality.metrics.noise_sigma, '', false
              )}
            </div>
          </div>

          {/* 3. Brightness */}
          <div className="bg-slate-950/70 p-3 rounded-xl border border-slate-800 flex flex-col justify-between">
            <div>
              <div className="text-[10px] uppercase font-mono text-slate-500">Mean Luminance</div>
              <div className="text-sm font-bold text-slate-200 font-mono mt-1">
                {imageQuality.metrics.brightness_mean}
                {enhancedQuality && (
                  <span className="text-brand-300 font-normal"> → {enhancedQuality.metrics.brightness_mean}</span>
                )}
              </div>
            </div>
            <div className="mt-2 flex items-center justify-between">
              <span className="text-[10px] text-slate-400">{imageQuality.metrics.brightness_status}</span>
              {enhancedQuality && getDeltaBadge(
                enhancedQuality.metrics.brightness_mean - imageQuality.metrics.brightness_mean
              )}
            </div>
          </div>

          {/* 4. Contrast */}
          <div className="bg-slate-950/70 p-3 rounded-xl border border-slate-800 flex flex-col justify-between">
            <div>
              <div className="text-[10px] uppercase font-mono text-slate-500">Contrast Std (σ)</div>
              <div className="text-sm font-bold text-slate-200 font-mono mt-1">
                {imageQuality.metrics.contrast_std}
                {enhancedQuality && (
                  <span className="text-brand-300 font-normal"> → {enhancedQuality.metrics.contrast_std}</span>
                )}
              </div>
            </div>
            <div className="mt-2 flex items-center justify-between">
              <span className="text-[10px] text-slate-400">{imageQuality.metrics.contrast_status}</span>
              {enhancedQuality && getDeltaBadge(
                enhancedQuality.metrics.contrast_std - imageQuality.metrics.contrast_std
              )}
            </div>
          </div>

          {/* 5. Dark Channel Haze */}
          <div className="bg-slate-950/70 p-3 rounded-xl border border-slate-800 flex flex-col justify-between">
            <div>
              <div className="text-[10px] uppercase font-mono text-slate-500">Dark Channel Haze</div>
              <div className="text-sm font-bold text-slate-200 font-mono mt-1">
                {imageQuality.metrics.fog_dark_channel}
                {enhancedQuality && (
                  <span className="text-brand-300 font-normal"> → {enhancedQuality.metrics.fog_dark_channel}</span>
                )}
              </div>
            </div>
            <div className="mt-2 flex items-center justify-between">
              <span className="text-[10px] text-slate-400">{imageQuality.metrics.fog_status}</span>
              {enhancedQuality && getDeltaBadge(
                imageQuality.metrics.fog_dark_channel - enhancedQuality.metrics.fog_dark_channel, '', false
              )}
            </div>
          </div>

          {/* 6. Readability Grade */}
          <div className="bg-slate-950/70 p-3 rounded-xl border border-slate-800 flex flex-col justify-between">
            <div>
              <div className="text-[10px] uppercase font-mono text-slate-500">Readability Score</div>
              <div className="text-sm font-bold text-brand-300 font-mono mt-1">
                {imageQuality.readability_score}
                {enhancedQuality && (
                  <span className="text-emerald-300"> → {enhancedQuality.readability_score}</span>
                )}
              </div>
            </div>
            <div className="mt-2 flex items-center justify-between">
              <span className="text-[10px] text-slate-400">{imageQuality.readability_grade}</span>
              {enhancedQuality && getDeltaBadge(
                enhancedQuality.readability_score - imageQuality.readability_score, '/100'
              )}
            </div>
          </div>
        </div>

        <div className="text-[11px] text-slate-400 bg-slate-950/50 p-3 rounded-lg border border-slate-800/60 leading-relaxed">
          <strong>Scientific Principle:</strong> CLAHE, Koschmieder dark-channel inversion, and deep residual RCAB networks recover local contrast, restore edge steepness, and suppress sensor noise. However, they cannot synthesize high-frequency information lost to total sensor saturation or complete occlusion. Both prediction branches operate independently on the identical GTSRB CNN checkpoint.
        </div>
      </div>
    </div>
  );
};
