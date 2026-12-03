import React, { useState } from 'react';
import { 
  Upload, Sparkles, AlertCircle, RefreshCw, Layers, CheckCircle2, FileImage,
  AlertOctagon, AlertTriangle
} from 'lucide-react';
import { api, getApiBaseUrl } from '../api/client';
import { FourViewComparison } from '../components/FourViewComparison';

const SAMPLE_SIGNS = [
  { id: 14, name: 'Stop Sign (Cls 14)' },
  { id: 13, name: 'Yield (Cls 13)' },
  { id: 2, name: 'Speed 50 km/h (Cls 2)' },
  { id: 17, name: 'No Entry (Cls 17)' },
  { id: 12, name: 'Priority Road (Cls 12)' },
  { id: 25, name: 'Road Work (Cls 25)' }
];

export const RecognitionPage: React.FC = () => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [enhance, setEnhance] = useState<boolean>(true);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [predictionData, setPredictionData] = useState<any>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setSelectedFile(file);
      const reader = new FileReader();
      reader.onload = (event) => {
        setPreviewUrl(event.target?.result as string);
      };
      reader.readAsDataURL(file);
      setPredictionData(null);
      setError(null);
    }
  };

  const handleSelectSample = async (classId: number) => {
    try {
      setLoading(true);
      setError(null);
      // Fetch thumbnail from static dataset
      const res = await fetch(`${getApiBaseUrl()}/dataset/class_${classId}.png`);
      const blob = await res.blob();
      const file = new File([blob], `sample_class_${classId}.png`, { type: 'image/png' });
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(blob));
      setPredictionData(null);
    } catch (err: any) {
      setError(`Failed to load sample sign: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const handleClassify = async () => {
    if (!selectedFile && !previewUrl) {
      setError('Please select or upload a traffic sign image first.');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      if (selectedFile) {
        const formData = new FormData();
        formData.append('file', selectedFile);
        formData.append('enhance', String(enhance));
        formData.append('source', 'upload');
        const res = await api.predictFile(formData);
        setPredictionData(res);
      } else if (previewUrl) {
        const res = await api.predictJson({
          image_base64: previewUrl,
          enhance,
          source: 'sample'
        });
        setPredictionData(res);
      }
    } catch (err: any) {
      setError(err.message || 'Prediction failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white tracking-tight">Traffic Sign Recognition</h1>
        <p className="text-xs text-slate-400 mt-1">
          Upload or capture a traffic sign image. Runs quality assessment, optional enhancement, and 43-class GTSRB CNN classification.
        </p>
      </div>

      {/* Control Box & File Selector */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Upload Dropzone */}
        <div className="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <h2 className="text-sm font-semibold text-slate-200">Select or Upload Image</h2>
            <div className="flex items-center space-x-2">
              <label className="flex items-center space-x-2 cursor-pointer text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={enhance}
                  onChange={(e) => setEnhance(e.target.checked)}
                  className="rounded bg-slate-800 border-slate-700 text-brand-600 focus:ring-0 focus:ring-offset-0"
                />
                <span className="flex items-center space-x-1">
                  <Sparkles className="w-3.5 h-3.5 text-brand-400" />
                  <span>Enable Image Enhancement Pipeline</span>
                </span>
              </label>
            </div>
          </div>

          <div className="border-2 border-dashed border-slate-700/80 hover:border-brand-500/80 rounded-xl p-6 text-center transition bg-slate-950/40 relative">
            <input
              type="file"
              accept="image/*"
              onChange={handleFileChange}
              className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
            />
            <div className="space-y-2 pointer-events-none">
              <Upload className="w-8 h-8 mx-auto text-brand-400" />
              <div className="text-xs font-semibold text-slate-200">
                Drag and drop sign photo or click to browse
              </div>
              <p className="text-[11px] text-slate-500">
                Supports JPG, PNG, WEBP from camera or drive (Max 10MB)
              </p>
            </div>
          </div>

          {/* Quick Select GTSRB Benchmark Samples */}
          <div className="space-y-2 pt-2">
            <div className="text-xs font-medium text-slate-400 font-mono uppercase text-[10px]">
              Or quick-select GTSRB benchmark sign:
            </div>
            <div className="flex flex-wrap gap-2">
              {SAMPLE_SIGNS.map((s) => (
                <button
                  key={s.id}
                  onClick={() => handleSelectSample(s.id)}
                  className="px-3 py-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 text-slate-300 text-xs border border-slate-700/60 transition flex items-center space-x-1.5"
                >
                  <FileImage className="w-3 h-3 text-brand-400" />
                  <span>{s.name}</span>
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Selected Preview & Execute Button */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg flex flex-col justify-between space-y-4">
          <div className="space-y-3">
            <h2 className="text-sm font-semibold text-slate-200 border-b border-slate-800 pb-3">Selected Image Preview</h2>
            <div className="h-44 bg-slate-950 rounded-xl border border-slate-800 flex items-center justify-center overflow-hidden p-2">
              {previewUrl ? (
                <img src={previewUrl} alt="Preview" className="h-full object-contain rounded-lg" />
              ) : (
                <span className="text-xs text-slate-500 font-mono">No image selected yet</span>
              )}
            </div>
          </div>

          <div className="space-y-2">
            {error && (
              <div className="text-xs text-rose-400 bg-rose-950/40 p-2.5 rounded-lg border border-rose-800/60 flex items-start space-x-1.5">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{error}</span>
              </div>
            )}
            <button
              onClick={handleClassify}
              disabled={loading || (!selectedFile && !previewUrl)}
              className="w-full py-2.5 px-4 bg-brand-600 hover:bg-brand-500 disabled:opacity-50 text-white rounded-xl text-xs font-semibold shadow-lg shadow-brand-600/20 transition flex items-center justify-center space-x-2"
            >
              {loading ? (
                <>
                  <RefreshCw className="w-4 h-4 animate-spin" />
                  <span>Processing CNN Inference...</span>
                </>
              ) : (
                <>
                  <CheckCircle2 className="w-4 h-4" />
                  <span>Run Recognition & Analysis</span>
                </>
              )}
            </button>
          </div>
        </div>
      </div>

      {/* Recognition Output & Validation Results */}
      {predictionData && (
        <div className="space-y-4 pt-2">
          {/* 1. NOT A TRAFFIC SIGN Rejection Card (Requirement 2 & 6) */}
          {(predictionData.is_traffic_sign === false || predictionData.status === 'NOT_A_TRAFFIC_SIGN') && (
            <div className="p-6 rounded-xl bg-rose-950/40 border-2 border-rose-600/80 shadow-2xl space-y-3 animate-fade-in">
              <div className="flex items-center space-x-3">
                <div className="w-12 h-12 rounded-xl bg-rose-600/20 border border-rose-500/50 flex items-center justify-center shrink-0">
                  <AlertOctagon className="w-7 h-7 text-rose-400" />
                </div>
                <div>
                  <h2 className="text-2xl font-black text-rose-300 tracking-tight">
                    It's not a traffic sign.
                  </h2>
                  <p className="text-xs text-rose-200/90 mt-0.5">
                    No traffic sign from supported classes was detected. Predictions and confidence scores are strictly withheld for non-sign objects (people, animals, vehicles, buildings, scenery, food).
                  </p>
                </div>
              </div>
            </div>
          )}

          {/* 2. Uncertain / Blurry Sign Notice (Requirement 7) */}
          {predictionData.status === 'UNCERTAIN_SIGN' && (
            <div className="p-4 rounded-xl bg-amber-950/50 border border-amber-600/80 text-amber-200 flex items-start space-x-3 shadow-lg">
              <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
              <div className="space-y-1">
                <div className="text-xs font-bold text-amber-300 font-mono">
                  {predictionData.readability_warning || 'Traffic sign detected, but image is blurry, unclear or partially visible.'}
                </div>
                <p className="text-[11px] text-amber-200/80">
                  Model features align with a traffic sign, but severe degradation reduces certainty.
                </p>
              </div>
            </div>
          )}

          {/* 3. Multi-Sign Scene Recognition Breakdown (Requirement 8) */}
          {predictionData.all_sign_detections && predictionData.all_sign_detections.length > 1 && (
            <div className="p-5 rounded-xl bg-slate-900 border border-slate-800 space-y-3 shadow-lg">
              <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                <div className="flex items-center space-x-2 text-sm font-bold text-slate-100">
                  <Layers className="w-4 h-4 text-brand-400" />
                  <span>Multiple Traffic Signs Detected ({predictionData.all_sign_detections.length})</span>
                </div>
                <span className="text-[10px] font-mono text-slate-400">Each sign recognized separately</span>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
                {predictionData.all_sign_detections.map((d: any, idx: number) => (
                  <div key={idx} className="p-3 bg-slate-950/70 rounded-lg border border-slate-800 space-y-1.5">
                    <div className="flex items-center justify-between">
                      <span className="text-[10px] font-mono font-bold text-brand-400 uppercase">Sign #{idx + 1}</span>
                      <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-950 border border-emerald-800 text-emerald-300">
                        {d.confidence_percentage}% Conf
                      </span>
                    </div>
                    <div className="text-xs font-bold text-slate-200">{d.predicted_class_name}</div>
                    <div className="text-[10px] text-slate-400 font-mono">Category: {d.category}</div>
                    {d.bounding_box && (
                      <div className="text-[9px] text-slate-500 font-mono">
                        Box: [{d.bounding_box.x}, {d.bounding_box.y}, {d.bounding_box.w}x{d.bounding_box.h}]
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* 4. Four-View Inspection Comparison (Only when a valid/uncertain sign is confirmed) */}
          {predictionData.original_prediction && (
            <>
              <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                <h2 className="text-base font-bold text-white tracking-tight flex items-center space-x-2">
                  <span>Four-View Inspection &amp; Recognition Output</span>
                  <span className="text-xs font-mono font-normal text-slate-400">
                    (Inference: {predictionData.latency_ms} ms)
                  </span>
                </h2>
              </div>

              <FourViewComparison
                originalImageBase64={predictionData.original_image_base64}
                enhancedImageBase64={predictionData.enhanced_image_base64}
                enhancedApplied={predictionData.enhanced_applied}
                pipelineSteps={predictionData.enhancement_pipeline_steps}
                imageQuality={predictionData.image_quality}
                enhancedQuality={predictionData.enhanced_image_quality}
                originalPrediction={predictionData.original_prediction}
                enhancedPrediction={predictionData.enhanced_prediction}
                predictionComparison={predictionData.prediction_comparison}
                readabilityWarning={predictionData.readability_warning}
              />
            </>
          )}
        </div>
      )}
    </div>
  );
};
