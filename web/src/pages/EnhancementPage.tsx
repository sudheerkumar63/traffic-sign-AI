import React, { useState } from 'react';
import { 
  Sparkles, Upload, RefreshCw, AlertTriangle, ArrowRight, CheckCircle2, Sliders, ShieldCheck
} from 'lucide-react';
import { api } from '../api/client';
import { FourViewComparison } from '../components/FourViewComparison';

export const EnhancementPage: React.FC = () => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<any>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setSelectedFile(file);
      const reader = new FileReader();
      reader.onload = (event) => {
        setPreviewUrl(event.target?.result as string);
      };
      reader.readAsDataURL(file);
      setResult(null);
      setError(null);
    }
  };

  const handleEnhance = async () => {
    if (!selectedFile && !previewUrl) {
      setError('Please select an image first.');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      // Use predict endpoint with enhance=true to produce complete 4-view comparison
      let res;
      if (selectedFile) {
        const fd = new FormData();
        fd.append('file', selectedFile);
        fd.append('enhance', 'true');
        fd.append('source', 'enhancement_lab');
        res = await api.predictFile(fd);
      } else {
        res = await api.predictJson({
          image_base64: previewUrl!,
          enhance: true,
          source: 'enhancement_lab'
        });
      }
      setResult(res);
    } catch (err: any) {
      setError(err.message || 'Enhancement failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white tracking-tight">Image Enhancement Pipeline</h1>
        <p className="text-xs text-slate-400 mt-1">
          Adaptive multi-stage restoration: Edge-preserving bilateral denoising, LAB-space CLAHE, low-light gamma correction, and calibrated unsharp deblurring.
        </p>
      </div>

      {/* Upload & Run Strip */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-4">
          <div className="flex items-center space-x-3">
            <label className="px-4 py-2 bg-slate-800 hover:bg-slate-700 text-slate-200 rounded-xl text-xs font-medium border border-slate-700 cursor-pointer transition flex items-center space-x-2">
              <Upload className="w-4 h-4 text-brand-400" />
              <span>Choose Image to Enhance</span>
              <input type="file" accept="image/*" onChange={handleFileChange} className="hidden" />
            </label>
            {selectedFile && (
              <span className="text-xs text-slate-400 font-mono truncate max-w-[200px]">
                {selectedFile.name}
              </span>
            )}
          </div>

          <button
            onClick={handleEnhance}
            disabled={loading || (!selectedFile && !previewUrl)}
            className="px-5 py-2 bg-brand-600 hover:bg-brand-500 disabled:opacity-50 text-white rounded-xl text-xs font-semibold shadow-md shadow-brand-600/20 transition flex items-center space-x-2"
          >
            {loading ? (
              <>
                <RefreshCw className="w-4 h-4 animate-spin" />
                <span>Running Quality Analysis & Enhancement...</span>
              </>
            ) : (
              <>
                <Sparkles className="w-4 h-4" />
                <span>Run Quality Assessment & Enhancement</span>
              </>
            )}
          </button>
        </div>

        {error && (
          <div className="text-xs text-rose-400 bg-rose-950/40 p-3 rounded-lg border border-rose-800/60">
            {error}
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-4 gap-3 text-xs">
          <div className="p-3 bg-slate-950/60 rounded-lg border border-slate-800">
            <span className="text-brand-400 font-mono font-bold block">Stage 1: Defogging</span>
            <span className="text-slate-400 text-[11px]">Dark-channel atmospheric scattering inversion</span>
          </div>
          <div className="p-3 bg-slate-950/60 rounded-lg border border-slate-800">
            <span className="text-brand-400 font-mono font-bold block">Stage 2: Illumination</span>
            <span className="text-slate-400 text-[11px]">Adaptive gamma + CLAHE in LAB luminance</span>
          </div>
          <div className="p-3 bg-slate-950/60 rounded-lg border border-slate-800">
            <span className="text-brand-400 font-mono font-bold block">Stage 3: Denoising</span>
            <span className="text-slate-400 text-[11px]">Edge-preserving bilateral filter (adaptive)</span>
          </div>
          <div className="p-3 bg-slate-950/60 rounded-lg border border-slate-800">
            <span className="text-brand-400 font-mono font-bold block">Stage 4: AI Restoration</span>
            <span className="text-slate-400 text-[11px]">Deep RCAB residual channel-attention network</span>
          </div>
        </div>
      </div>

      {/* 4-View Comparison (Requirement 3) */}
      {result && (
        <FourViewComparison
          originalImageBase64={result.original_image_base64}
          enhancedImageBase64={result.enhanced_image_base64}
          enhancedApplied={result.enhanced_applied}
          pipelineSteps={result.enhancement_pipeline_steps}
          imageQuality={result.image_quality}
          enhancedQuality={result.enhanced_image_quality}
          originalPrediction={result.original_prediction}
          enhancedPrediction={result.enhanced_prediction}
          predictionComparison={result.prediction_comparison}
          readabilityWarning={result.readability_warning}
        />
      )}
    </div>
  );
};
