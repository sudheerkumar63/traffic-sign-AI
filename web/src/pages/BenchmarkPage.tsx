import React, { useState, useEffect, useRef } from 'react';
import { 
  BarChart3, Scale, Zap, HardDrive, Maximize2, X, CheckCircle2, 
  Info, ShieldCheck, Layers, Upload, AlertTriangle, 
  AlertCircle, RefreshCw, Check, XCircle, Sparkles, Image as ImageIcon
} from 'lucide-react';
import { api, getApiBaseUrl } from '../api/client';

interface BenchmarkFigure {
  id: string;
  figNumber: string;
  title: string;
  subtitle: string;
  imageSrc: string;
  badge: string;
  badgeColor: string;
  explanation: string;
  keyTakeaway: string;
}

const figures: BenchmarkFigure[] = [
  {
    id: 'fig1',
    figNumber: 'Figure 1',
    title: 'Overall Performance & Efficiency Benchmark',
    subtitle: 'Top-1 Acc, Top-5 Acc, Macro F1, Weighted F1, Latency, and Model Disk Size',
    imageSrc: '/benchmark_figures/fig1_overall_performance_comparison.png',
    badge: 'Executive Summary',
    badgeColor: 'bg-blue-900/60 text-blue-300 border-blue-700/60',
    explanation: 'Comparative evaluation across all 12,630 official GTSRB unseen test images. TrafficSignCNN achieves 98.38% Top-1 accuracy compared to 86.64% for YOLO11n-cls, while also running faster on CPU (2.73 ms end-to-end vs. 3.94 ms).',
    keyTakeaway: 'TrafficSignCNN outperforms YOLO11n-cls by +11.74% in Top-1 accuracy and runs 1.44x faster end-to-end on CPU.'
  },
  {
    id: 'fig2',
    figNumber: 'Figure 2',
    title: 'Per-Class Accuracy Across All 43 GTSRB Classes',
    subtitle: 'Class-by-class comparison spanning 0% to 100% test accuracy',
    imageSrc: '/benchmark_figures/fig2_per_class_accuracy_comparison.png',
    badge: 'Full 0–100% Spectrum',
    badgeColor: 'bg-amber-900/60 text-amber-300 border-amber-700/60',
    explanation: 'Detailed breakdown across every single German traffic sign category. Displays the complete 0% to 100% spectrum, revealing how TrafficSignCNN maintains >90% accuracy across almost all signs, while YOLO exhibits severe degradation on specific directional signs.',
    keyTakeaway: 'YOLO drops sharply on directional signs (e.g., Class 37 at 1.67% and Class 19 at 30.00%) due to horizontal flip augmentations during training.'
  },
  {
    id: 'fig3',
    figNumber: 'Figure 3',
    title: 'Side-by-Side Normalized Confusion Matrices',
    subtitle: '43×43 row-normalized recall heatmaps highlighting error distributions',
    imageSrc: '/benchmark_figures/fig3_side_by_side_confusion_matrices.png',
    badge: 'Error Distribution',
    badgeColor: 'bg-purple-900/60 text-purple-300 border-purple-700/60',
    explanation: 'Visualizes exact confusion patterns. TrafficSignCNN exhibits a razor-sharp diagonal with minimal off-diagonal leakage (max single error pair is only 26 samples). In contrast, YOLO shows prominent off-diagonal hotspots corresponding to digit confusion (80 km/h vs 30 km/h) and left/right mirror inversions.',
    keyTakeaway: 'YOLO produced 285 directional mirror confusions compared to 0 for TrafficSignCNN, confirming the impact of orientation preservation.'
  },
  {
    id: 'fig4',
    figNumber: 'Figure 4',
    title: 'Environmental Robustness & Degradation Curves',
    subtitle: 'Realistic photographic corruptions (N=600 each) vs. legacy synthetic test suite (N=43 each)',
    imageSrc: '/benchmark_figures/fig4_environmental_robustness_comparison.png',
    badge: 'Weather & Corruptions',
    badgeColor: 'bg-emerald-900/60 text-emerald-300 border-emerald-700/60',
    explanation: 'Left: Both models evaluated under realistic physics-based corruptions (Defocus Blur, Motion Blur, Atmospheric Fog, Low-Light, and Sensor Noise). Right: Evaluation on the 6 legacy synthetic test folders, proving that the ~20.9% historical dashboard accuracy was caused by identical synthetic drawings.',
    keyTakeaway: 'TrafficSignCNN demonstrates superior noise resilience (+35.7%) and motion blur resistance (+28.7%) on real photographic traffic signs.'
  },
  {
    id: 'fig5',
    figNumber: 'Figure 5',
    title: 'Accuracy vs. Latency vs. Model Size Pareto Frontier',
    subtitle: 'Multi-objective trade-off analysis for edge and embedded deployment',
    imageSrc: '/benchmark_figures/fig5_efficiency_pareto_frontier.png',
    badge: 'Deployment Trade-off',
    badgeColor: 'bg-cyan-900/60 text-cyan-300 border-cyan-700/60',
    explanation: 'Bubble plot showing CPU single-image inference latency on the X-axis (lower is better) and Top-1 accuracy on the Y-axis (higher is better). Bubble area is proportional to model disk footprint (5.77 MB vs. 3.14 MB).',
    keyTakeaway: 'TrafficSignCNN defines the optimal Pareto frontier for road sign classification, offering the highest accuracy and lowest CPU latency.'
  }
];

// GTSRB 43 Classes Taxonomy
const GTSRB_CLASS_LIST = [
  { id: 0, name: "Speed limit (20km/h)", category: "Speed Limit" },
  { id: 1, name: "Speed limit (30km/h)", category: "Speed Limit" },
  { id: 2, name: "Speed limit (50km/h)", category: "Speed Limit" },
  { id: 3, name: "Speed limit (60km/h)", category: "Speed Limit" },
  { id: 4, name: "Speed limit (70km/h)", category: "Speed Limit" },
  { id: 5, name: "Speed limit (80km/h)", category: "Speed Limit" },
  { id: 6, name: "End of speed limit (80km/h)", category: "Derestriction" },
  { id: 7, name: "Speed limit (100km/h)", category: "Speed Limit" },
  { id: 8, name: "Speed limit (120km/h)", category: "Speed Limit" },
  { id: 9, name: "No passing", category: "Prohibitory" },
  { id: 10, name: "No passing for vehicles over 3.5 metric tons", category: "Prohibitory" },
  { id: 11, name: "Right-of-way at next intersection", category: "Danger/Warning" },
  { id: 12, name: "Priority road", category: "Priority" },
  { id: 13, name: "Yield", category: "Yield/Priority" },
  { id: 14, name: "Stop", category: "Stop/Mandatory" },
  { id: 15, name: "No vehicles", category: "Prohibitory" },
  { id: 16, name: "Vehicles over 3.5 metric tons prohibited", category: "Prohibitory" },
  { id: 17, name: "No entry", category: "Prohibitory" },
  { id: 18, name: "General caution", category: "Danger/Warning" },
  { id: 19, name: "Dangerous curve to the left", category: "Danger/Warning" },
  { id: 20, name: "Dangerous curve to the right", category: "Danger/Warning" },
  { id: 21, name: "Double curve", category: "Danger/Warning" },
  { id: 22, name: "Bumpy road", category: "Danger/Warning" },
  { id: 23, name: "Slippery road", category: "Danger/Warning" },
  { id: 24, name: "Road narrows on the right", category: "Danger/Warning" },
  { id: 25, name: "Road work", category: "Danger/Warning" },
  { id: 26, name: "Traffic signals", category: "Danger/Warning" },
  { id: 27, name: "Pedestrians", category: "Danger/Warning" },
  { id: 28, name: "Children crossing", category: "Danger/Warning" },
  { id: 29, name: "Bicycles crossing", category: "Danger/Warning" },
  { id: 30, name: "Beware of ice/snow", category: "Danger/Warning" },
  { id: 31, name: "Wild animals crossing", category: "Danger/Warning" },
  { id: 32, name: "End of all speed and passing limits", category: "Derestriction" },
  { id: 33, name: "Turn right ahead", category: "Mandatory" },
  { id: 34, name: "Turn left ahead", category: "Mandatory" },
  { id: 35, name: "Ahead only", category: "Mandatory" },
  { id: 36, name: "Go straight or right", category: "Mandatory" },
  { id: 37, name: "Go straight or left", category: "Mandatory" },
  { id: 38, name: "Keep right", category: "Mandatory" },
  { id: 39, name: "Keep left", category: "Mandatory" },
  { id: 40, name: "Roundabout mandatory", category: "Mandatory" },
  { id: 41, name: "End of no passing", category: "Derestriction" },
  { id: 42, name: "End of no passing by vehicles over 3.5 metric tons", category: "Derestriction" }
];

interface TopCandidate {
  class_id: number;
  class_name: string;
  category: string;
  probability: number;
  percentage: number;
}

interface ModelPredictionResult {
  model_name: string;
  input_resolution: string;
  predicted_class_id: number;
  predicted_class_name: string;
  category: string;
  confidence: number;
  confidence_percentage: number;
  latency_ms: number;
  top5: TopCandidate[];
  is_correct: boolean | null;
}

interface ComparisonMetrics {
  same_prediction: boolean;
  confidence_difference_percentage: number;
  higher_confidence_model: string;
  latency_difference_ms: number;
  faster_model: string;
  summary: string;
}

interface ComparisonApiResponse {
  status: 'SUCCESS' | 'NOT_A_TRAFFIC_SIGN' | 'ERROR';
  is_traffic_sign: boolean;
  message?: string;
  readability_warning?: string;
  image_preview_base64?: string;
  ground_truth?: {
    provided: boolean;
    class_id: number | null;
    class_name: string | null;
  };
  cnn?: ModelPredictionResult | null;
  yolo?: ModelPredictionResult | null;
  comparison?: ComparisonMetrics | null;
}

export const BenchmarkPage: React.FC = () => {
  const [selectedFigure, setSelectedFigure] = useState<BenchmarkFigure | null>(null);

  // Live Comparison State
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [groundTruthId, setGroundTruthId] = useState<number | ''>('');
  const [isComparing, setIsComparing] = useState<boolean>(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [compareResult, setCompareResult] = useState<ComparisonApiResponse | null>(null);
  const [isDragOver, setIsDragOver] = useState<boolean>(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Close modal on Escape key
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setSelectedFigure(null);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  // Cleanup object URL on unmount or file change
  useEffect(() => {
    return () => {
      if (previewUrl && previewUrl.startsWith('blob:')) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const handleFileSelect = (file: File) => {
    if (!file.type.match(/^image\/(jpeg|png|jpg)$/i)) {
      setCompareError('Please select a valid image file (.jpg, .jpeg, or .png)');
      return;
    }
    if (file.size > 15 * 1024 * 1024) {
      setCompareError('Image file size exceeds the 15 MB limit.');
      return;
    }

    setCompareError(null);
    setCompareResult(null);
    setSelectedFile(file);

    if (previewUrl && previewUrl.startsWith('blob:')) {
      URL.revokeObjectURL(previewUrl);
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = () => {
    setIsDragOver(false);
  };

  // Quick preset loader helper
  const loadPresetSample = async (samplePath: string, presetName: string, suggestedClassId: number | '') => {
    try {
      setIsComparing(true);
      setCompareError(null);
      setCompareResult(null);

      const resp = await fetch(`${getApiBaseUrl()}${samplePath}`);
      if (!resp.ok) {
        throw new Error(`Failed to load preset image: ${resp.statusText}`);
      }
      const blob = await resp.blob();
      const file = new File([blob], `${presetName}.jpg`, { type: 'image/jpeg' });
      
      setSelectedFile(file);
      setGroundTruthId(suggestedClassId);
      
      if (previewUrl && previewUrl.startsWith('blob:')) {
        URL.revokeObjectURL(previewUrl);
      }
      const url = URL.createObjectURL(file);
      setPreviewUrl(url);

      // Automatically run comparison for preset
      const formData = new FormData();
      formData.append('file', file);
      if (suggestedClassId !== '') {
        formData.append('ground_truth_class_id', String(suggestedClassId));
      }

      const res = await api.compareModels(formData);
      setCompareResult(res);
    } catch (err: any) {
      setCompareError(err.message || 'Error loading sample image.');
    } finally {
      setIsComparing(false);
    }
  };

  // Run live comparison
  const executeComparison = async () => {
    if (!selectedFile) {
      setCompareError('Please select or upload an image first.');
      return;
    }

    try {
      setIsComparing(true);
      setCompareError(null);

      const formData = new FormData();
      formData.append('file', selectedFile);
      if (groundTruthId !== '') {
        formData.append('ground_truth_class_id', String(groundTruthId));
      }

      const res = await api.compareModels(formData);
      setCompareResult(res);
    } catch (err: any) {
      setCompareError(err.message || 'Inference failed. Ensure backend server is running.');
    } finally {
      setIsComparing(false);
    }
  };

  const handleReset = () => {
    setSelectedFile(null);
    if (previewUrl && previewUrl.startsWith('blob:')) {
      URL.revokeObjectURL(previewUrl);
    }
    setPreviewUrl(null);
    setGroundTruthId('');
    setCompareResult(null);
    setCompareError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const getCategoryBadgeClass = (category: string) => {
    switch (category) {
      case 'Speed Limit':
        return 'bg-blue-950/80 text-blue-300 border-blue-800';
      case 'Danger/Warning':
        return 'bg-amber-950/80 text-amber-300 border-amber-800';
      case 'Mandatory':
        return 'bg-cyan-950/80 text-cyan-300 border-cyan-800';
      case 'Prohibitory':
        return 'bg-rose-950/80 text-rose-300 border-rose-800';
      case 'Priority':
      case 'Yield/Priority':
      case 'Stop/Mandatory':
        return 'bg-emerald-950/80 text-emerald-300 border-emerald-800';
      default:
        return 'bg-slate-800 text-slate-300 border-slate-700';
    }
  };

  return (
    <div className="space-y-8 pb-12">
      {/* Header Section */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-800 pb-5">
        <div>
          <div className="flex items-center space-x-2.5">
            <div className="p-2 rounded-lg bg-brand-500/10 border border-brand-500/30 text-brand-400">
              <Scale className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-2xl font-bold text-white tracking-tight">Model Benchmark Comparison</h1>
              <p className="text-xs text-slate-400 mt-0.5">
                Scientific evaluation & live comparative testing: TrafficSignCNN vs. Ultralytics YOLO11n-cls.
              </p>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="px-2.5 py-1 rounded-md text-xs font-mono bg-slate-800 text-slate-300 border border-slate-700">
            GTSRB Unseen: 12,630 signs
          </span>
          <span className="px-2.5 py-1 rounded-md text-xs font-mono bg-brand-950/80 text-brand-300 border border-brand-800">
            43 Classes (0–42)
          </span>
          <span className="px-2.5 py-1 rounded-md text-xs font-mono bg-emerald-950/80 text-emerald-300 border border-emerald-800">
            Live Dual Inference
          </span>
        </div>
      </div>

      {/* KPI Comparison Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {/* Card 1: Top-1 Accuracy */}
        <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-5 shadow-lg relative overflow-hidden">
          <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
            <span className="font-semibold uppercase tracking-wider flex items-center gap-1.5">
              <ShieldCheck className="w-4 h-4 text-emerald-400" /> Top-1 Test Accuracy
            </span>
            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-950 text-emerald-400 border border-emerald-800">
              CNN +11.74%
            </span>
          </div>
          <div className="grid grid-cols-2 gap-3 pt-2">
            <div className="p-3 bg-slate-950/60 rounded-lg border border-brand-500/30">
              <div className="text-[11px] text-brand-400 font-semibold mb-0.5">TrafficSignCNN</div>
              <div className="text-2xl font-bold font-mono text-white">98.38%</div>
              <div className="text-[10px] text-slate-400 mt-0.5">12,425 / 12,630 correct</div>
            </div>
            <div className="p-3 bg-slate-950/60 rounded-lg border border-slate-800">
              <div className="text-[11px] text-amber-400 font-semibold mb-0.5">YOLO11n-cls</div>
              <div className="text-2xl font-bold font-mono text-slate-300">86.64%</div>
              <div className="text-[10px] text-slate-400 mt-0.5">10,943 / 12,630 correct</div>
            </div>
          </div>
        </div>

        {/* Card 2: End-to-End Latency */}
        <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-5 shadow-lg relative overflow-hidden">
          <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
            <span className="font-semibold uppercase tracking-wider flex items-center gap-1.5">
              <Zap className="w-4 h-4 text-amber-400" /> End-to-End CPU Latency
            </span>
            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-blue-950 text-blue-400 border border-blue-800">
              CNN 1.44x Faster
            </span>
          </div>
          <div className="grid grid-cols-2 gap-3 pt-2">
            <div className="p-3 bg-slate-950/60 rounded-lg border border-brand-500/30">
              <div className="text-[11px] text-brand-400 font-semibold mb-0.5">TrafficSignCNN</div>
              <div className="text-2xl font-bold font-mono text-white">2.73 ms</div>
              <div className="text-[10px] text-slate-400 mt-0.5">Fwd: 2.60ms + TF: 0.13ms</div>
            </div>
            <div className="p-3 bg-slate-950/60 rounded-lg border border-slate-800">
              <div className="text-[11px] text-amber-400 font-semibold mb-0.5">YOLO11n-cls</div>
              <div className="text-2xl font-bold font-mono text-slate-300">3.94 ms</div>
              <div className="text-[10px] text-slate-400 mt-0.5">Ultralytics Predict (E2E)</div>
            </div>
          </div>
        </div>

        {/* Card 3: Model Disk Size */}
        <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-5 shadow-lg relative overflow-hidden">
          <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
            <span className="font-semibold uppercase tracking-wider flex items-center gap-1.5">
              <HardDrive className="w-4 h-4 text-blue-400" /> Model Storage Footprint
            </span>
            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-purple-950 text-purple-400 border border-purple-800">
              YOLO 45% Smaller
            </span>
          </div>
          <div className="grid grid-cols-2 gap-3 pt-2">
            <div className="p-3 bg-slate-950/60 rounded-lg border border-slate-800">
              <div className="text-[11px] text-brand-400 font-semibold mb-0.5">TrafficSignCNN</div>
              <div className="text-2xl font-bold font-mono text-white">5.77 MB</div>
              <div className="text-[10px] text-slate-400 mt-0.5">1,507,019 parameters</div>
            </div>
            <div className="p-3 bg-slate-950/60 rounded-lg border border-brand-500/30">
              <div className="text-[11px] text-amber-400 font-semibold mb-0.5">YOLO11n-cls</div>
              <div className="text-2xl font-bold font-mono text-amber-300">3.14 MB</div>
              <div className="text-[10px] text-slate-400 mt-0.5">1,581,107 parameters</div>
            </div>
          </div>
        </div>
      </div>

      {/* ========================================================================= */}
      {/* LIVE IMAGE-BASED CNN vs YOLO COMPARISON SECTION */}
      {/* ========================================================================= */}
      <div className="bg-slate-900/90 border border-slate-800 rounded-xl overflow-hidden shadow-xl">
        {/* Section Header */}
        <div className="p-5 bg-gradient-to-r from-slate-950 via-slate-900 to-slate-950 border-b border-slate-800 flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <span className="p-1.5 rounded-md bg-brand-500/20 text-brand-400 border border-brand-500/30">
                <Sparkles className="w-4 h-4" />
              </span>
              <h2 className="text-lg font-bold text-white tracking-tight">
                Live Image-Based CNN vs YOLO Comparison
              </h2>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-950 text-emerald-400 border border-emerald-800 font-medium">
                Real-Time Inference
              </span>
            </div>
            <p className="text-xs text-slate-400 mt-1">
              Upload any JPG or PNG image to evaluate both production models simultaneously under identical conditions.
            </p>
          </div>

          {/* Quick Presets */}
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] text-slate-400 font-mono mr-1 hidden sm:inline">Review Presets:</span>
            <button
              type="button"
              onClick={() => loadPresetSample('/dataset/val_clear/cls_14.jpg', 'sample_stop_sign', 14)}
              disabled={isComparing}
              className="px-2.5 py-1 text-[11px] font-mono rounded bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition disabled:opacity-50"
            >
              Stop (Cls 14)
            </button>
            <button
              type="button"
              onClick={() => loadPresetSample('/dataset/val_clear/cls_0.jpg', 'sample_speed_20', 0)}
              disabled={isComparing}
              className="px-2.5 py-1 text-[11px] font-mono rounded bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition disabled:opacity-50"
            >
              Speed 20 (Cls 0)
            </button>
            <button
              type="button"
              onClick={() => loadPresetSample('/dataset/val_clear/cls_13.jpg', 'sample_yield', 13)}
              disabled={isComparing}
              className="px-2.5 py-1 text-[11px] font-mono rounded bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition disabled:opacity-50"
            >
              Yield (Cls 13)
            </button>
            <button
              type="button"
              onClick={() => loadPresetSample('/dataset/sample_non_sign.jpg', 'sample_non_sign', '')}
              disabled={isComparing}
              className="px-2.5 py-1 text-[11px] font-mono rounded bg-rose-950/70 hover:bg-rose-900/80 text-rose-300 border border-rose-800 transition disabled:opacity-50"
              title="Test non-traffic sign rejection gate"
            >
              Non-Sign Test
            </button>
          </div>
        </div>

        {/* Section Content: Upload & Configuration Controls */}
        <div className="p-5 space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-12 gap-5 items-start">
            {/* Upload Zone */}
            <div className="md:col-span-7 space-y-3">
              <div
                onDrop={handleDrop}
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onClick={() => fileInputRef.current?.click()}
                className={`relative border-2 border-dashed rounded-xl p-5 text-center cursor-pointer transition flex flex-col items-center justify-center min-h-[170px] ${
                  isDragOver
                    ? 'border-brand-500 bg-brand-500/10'
                    : selectedFile
                    ? 'border-emerald-600/50 bg-emerald-950/10'
                    : 'border-slate-700 hover:border-slate-600 bg-slate-950/40'
                }`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/jpeg,image/png,image/jpg"
                  className="hidden"
                  onChange={(e) => {
                    if (e.target.files && e.target.files[0]) {
                      handleFileSelect(e.target.files[0]);
                    }
                  }}
                />

                <div className="p-3 rounded-full bg-slate-900 border border-slate-800 text-brand-400 mb-2">
                  <Upload className="w-5 h-5" />
                </div>
                <div className="text-xs font-semibold text-slate-200">
                  {selectedFile ? selectedFile.name : 'Click to select or drag & drop traffic sign image'}
                </div>
                <p className="text-[11px] text-slate-400 mt-1">
                  Supported: JPG, JPEG, PNG (Original image will be preserved and fed to both models)
                </p>
                {selectedFile && (
                  <span className="mt-2 text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">
                    Size: {(selectedFile.size / 1024).toFixed(1)} KB
                  </span>
                )}
              </div>
            </div>

            {/* Preview & Ground Truth Selector */}
            <div className="md:col-span-5 space-y-3">
              <div className="bg-slate-950/60 border border-slate-800 rounded-xl p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-300 flex items-center gap-1.5">
                    <ImageIcon className="w-3.5 h-3.5 text-brand-400" /> Image Preview
                  </span>
                  {selectedFile && (
                    <button
                      type="button"
                      onClick={handleReset}
                      className="text-[11px] text-slate-400 hover:text-rose-400 transition flex items-center gap-1"
                    >
                      <X className="w-3 h-3" /> Clear
                    </button>
                  )}
                </div>

                {/* Preview Thumbnail */}
                <div className="h-28 w-full bg-slate-900 rounded-lg border border-slate-800 flex items-center justify-center overflow-hidden relative">
                  {previewUrl ? (
                    <img
                      src={previewUrl}
                      alt="Input Preview"
                      className="max-h-full max-w-full object-contain"
                    />
                  ) : (
                    <div className="text-slate-600 text-xs flex flex-col items-center gap-1">
                      <ImageIcon className="w-6 h-6 opacity-40" />
                      <span>No image selected</span>
                    </div>
                  )}
                </div>

                {/* Optional Ground Truth Label Selector (Requirement 9) */}
                <div className="space-y-1">
                  <label className="text-[11px] font-medium text-slate-300 flex items-center justify-between">
                    <span>Optional Ground-Truth Label:</span>
                    <span className="text-[10px] text-slate-400 font-mono">
                      {groundTruthId === '' ? 'None (Neutral)' : `Class ${groundTruthId}`}
                    </span>
                  </label>
                  <select
                    value={groundTruthId}
                    onChange={(e) => setGroundTruthId(e.target.value === '' ? '' : Number(e.target.value))}
                    className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-brand-500 font-mono"
                  >
                    <option value="">-- None / Unlabeled (Do not evaluate correctness) --</option>
                    {GTSRB_CLASS_LIST.map((cls) => (
                      <option key={cls.id} value={cls.id}>
                        Class {cls.id}: {cls.name} ({cls.category})
                      </option>
                    ))}
                  </select>
                  <p className="text-[10px] text-slate-400 leading-tight">
                    * If selected, prediction correctness is strictly verified. If omitted, no correctness claim is made.
                  </p>
                </div>
              </div>

              {/* Action Buttons */}
              <div className="flex items-center gap-2 pt-1">
                <button
                  type="button"
                  onClick={executeComparison}
                  disabled={!selectedFile || isComparing}
                  className="flex-1 py-2 px-4 rounded-lg bg-brand-600 hover:bg-brand-500 text-white text-xs font-semibold shadow-md transition disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2"
                >
                  {isComparing ? (
                    <>
                      <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                      <span>Running Dual Inference...</span>
                    </>
                  ) : (
                    <>
                      <Sparkles className="w-3.5 h-3.5" />
                      <span>Run CNN vs YOLO Inference</span>
                    </>
                  )}
                </button>
                {selectedFile && (
                  <button
                    type="button"
                    onClick={handleReset}
                    disabled={isComparing}
                    className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 transition"
                    title="Reset All"
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            </div>
          </div>

          {/* Error Message */}
          {compareError && (
            <div className="p-3 bg-rose-950/60 border border-rose-800 rounded-lg text-xs text-rose-300 flex items-start gap-2 animate-in fade-in">
              <AlertCircle className="w-4 h-4 shrink-0 text-rose-400 mt-0.5" />
              <span>{compareError}</span>
            </div>
          )}

          {/* ===================================================================== */}
          {/* NON-TRAFFIC SIGN REJECTION BANNER (Requirement 10)                    */}
          {/* ===================================================================== */}
          {compareResult && compareResult.status === 'NOT_A_TRAFFIC_SIGN' && (
            <div className="p-4 bg-amber-950/50 border border-amber-800/80 rounded-xl space-y-2 animate-in fade-in">
              <div className="flex items-center gap-2 text-amber-300 font-semibold text-xs">
                <AlertTriangle className="w-4 h-4 text-amber-400" />
                <span>Image Rejected: Not a Recognizable Traffic Sign</span>
              </div>
              <p className="text-xs text-slate-300 leading-relaxed">
                {compareResult.message || 'The uploaded image does not contain a recognizable traffic sign or cannot be classified reliably.'}
              </p>
              <div className="p-2.5 rounded bg-slate-950/80 border border-amber-900/60 text-[11px] text-slate-400 font-mono">
                <strong>Safety Policy Gate:</strong> Both models were prevented from hallucinating or forcing an erroneous traffic sign classification on an invalid input. Neither TrafficSignCNN nor YOLO11n-cls produced an ungrounded label.
              </div>
            </div>
          )}

          {/* ===================================================================== */}
          {/* VALID COMPARISON RESULTS DISPLAY                                      */}
          {/* ===================================================================== */}
          {compareResult && compareResult.status === 'SUCCESS' && compareResult.cnn && compareResult.yolo && (
            <div className="space-y-5 pt-2 animate-in fade-in duration-300">
              {/* Automated Comparison Summary Header (Requirement 8) */}
              <div className="p-4 bg-slate-950/70 border border-slate-800 rounded-xl space-y-3">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-semibold text-slate-200">Comparison Outcome:</span>
                    {compareResult.comparison?.same_prediction ? (
                      <span className="px-2 py-0.5 text-xs font-mono font-semibold rounded bg-emerald-950 text-emerald-300 border border-emerald-800 flex items-center gap-1">
                        <Check className="w-3.5 h-3.5" /> Models Agree on Classification
                      </span>
                    ) : (
                      <span className="px-2 py-0.5 text-xs font-mono font-semibold rounded bg-amber-950 text-amber-300 border border-amber-800 flex items-center gap-1">
                        <AlertTriangle className="w-3.5 h-3.5" /> Prediction Disagreement
                      </span>
                    )}
                  </div>

                  {/* Ground Truth Status Notification (Requirement 9) */}
                  {compareResult.ground_truth?.provided ? (
                    <span className="text-xs font-mono text-slate-300 flex items-center gap-1">
                      <span className="text-slate-400">Ground Truth:</span>
                      <strong className="text-brand-300">
                        Class {compareResult.ground_truth.class_id} ({compareResult.ground_truth.class_name})
                      </strong>
                    </span>
                  ) : (
                    <span className="text-[11px] font-mono text-slate-400">
                      Unlabeled ground truth (neutral evaluation)
                    </span>
                  )}
                </div>

                {/* Comparison Highlights Bar */}
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-1 text-xs">
                  {/* Metric 1: Agreement */}
                  <div className="p-2.5 bg-slate-900/80 rounded-lg border border-slate-800">
                    <div className="text-[10px] text-slate-400 font-mono uppercase">Agreement Status</div>
                    <div className="text-sm font-semibold text-white mt-0.5">
                      {compareResult.comparison?.same_prediction ? '100% Agreement' : 'Disagreement'}
                    </div>
                    <div className="text-[10px] text-slate-400 mt-0.5">
                      {compareResult.comparison?.same_prediction
                        ? `Both picked Class ${compareResult.cnn.predicted_class_id}`
                        : `CNN: Cls ${compareResult.cnn.predicted_class_id} vs YOLO: Cls ${compareResult.yolo.predicted_class_id}`}
                    </div>
                  </div>

                  {/* Metric 2: Confidence Gap */}
                  <div className="p-2.5 bg-slate-900/80 rounded-lg border border-slate-800">
                    <div className="text-[10px] text-slate-400 font-mono uppercase">Confidence Margin</div>
                    <div className="text-sm font-semibold text-emerald-400 mt-0.5 font-mono">
                      {compareResult.comparison?.higher_confidence_model} +{compareResult.comparison?.confidence_difference_percentage}%
                    </div>
                    <div className="text-[10px] text-slate-400 mt-0.5">
                      CNN: {compareResult.cnn.confidence_percentage}% | YOLO: {compareResult.yolo.confidence_percentage}%
                    </div>
                  </div>

                  {/* Metric 3: Speed Advantage */}
                  <div className="p-2.5 bg-slate-900/80 rounded-lg border border-slate-800">
                    <div className="text-[10px] text-slate-400 font-mono uppercase">Latency Advantage</div>
                    <div className="text-sm font-semibold text-blue-400 mt-0.5 font-mono">
                      {compareResult.comparison?.faster_model} ({compareResult.comparison?.latency_difference_ms} ms faster)
                    </div>
                    <div className="text-[10px] text-slate-400 mt-0.5">
                      CNN: {compareResult.cnn.latency_ms} ms | YOLO: {compareResult.yolo.latency_ms} ms
                    </div>
                  </div>
                </div>

                {compareResult.comparison?.summary && (
                  <div className="text-[11px] text-slate-300 font-mono bg-slate-900/90 p-2.5 rounded border border-slate-800">
                    {compareResult.comparison.summary}
                  </div>
                )}
              </div>

              {/* Side-by-Side Model Comparison Cards (Requirement 7) */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                {/* Left Card: TrafficSignCNN */}
                <div className="bg-slate-950/70 border border-brand-500/30 rounded-xl p-5 shadow-lg space-y-4">
                  {/* Card Header */}
                  <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                    <div>
                      <div className="flex items-center gap-1.5">
                        <span className="w-2.5 h-2.5 rounded-full bg-brand-400 animate-pulse" />
                        <h3 className="text-sm font-bold text-brand-300 font-mono">TrafficSignCNN</h3>
                      </div>
                      <p className="text-[10px] text-slate-400 font-mono mt-0.5">
                        Resolution: {compareResult.cnn.input_resolution} RGB Normalized
                      </p>
                    </div>

                    <div className="text-right">
                      <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-brand-950 text-brand-300 border border-brand-800">
                        {compareResult.cnn.latency_ms} ms CPU
                      </span>
                    </div>
                  </div>

                  {/* Primary Prediction */}
                  <div className="p-3.5 bg-slate-900/80 rounded-lg border border-slate-800/80 space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-[10px] uppercase font-mono text-slate-400">Predicted Class:</span>
                      <span className={`text-[10px] font-mono px-2 py-0.5 rounded border ${getCategoryBadgeClass(compareResult.cnn.category)}`}>
                        {compareResult.cnn.category}
                      </span>
                    </div>

                    <div className="text-lg font-bold text-white tracking-tight">
                      Class {compareResult.cnn.predicted_class_id}: {compareResult.cnn.predicted_class_name}
                    </div>

                    {/* Ground truth verification badge (Strictly when supplied) */}
                    {compareResult.cnn.is_correct !== null && (
                      <div className="pt-1">
                        {compareResult.cnn.is_correct ? (
                          <div className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-800 text-[11px] font-mono font-semibold">
                            <CheckCircle2 className="w-3.5 h-3.5" /> Correct Prediction (Matches Ground Truth)
                          </div>
                        ) : (
                          <div className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-rose-950 text-rose-300 border border-rose-800 text-[11px] font-mono font-semibold">
                            <XCircle className="w-3.5 h-3.5" /> Incorrect Prediction (Differs from Ground Truth)
                          </div>
                        )}
                      </div>
                    )}

                    {/* Confidence Progress */}
                    <div className="space-y-1 pt-1">
                      <div className="flex items-center justify-between text-xs font-mono">
                        <span className="text-slate-400">Confidence Score:</span>
                        <span className="font-bold text-brand-300">{compareResult.cnn.confidence_percentage}%</span>
                      </div>
                      <div className="h-2 w-full bg-slate-800 rounded-full overflow-hidden">
                        <div
                          className="h-full bg-gradient-to-r from-brand-500 to-emerald-400 transition-all duration-500 rounded-full"
                          style={{ width: `${Math.min(100, compareResult.cnn.confidence_percentage)}%` }}
                        />
                      </div>
                    </div>
                  </div>

                  {/* Top-5 Predictions List */}
                  <div className="space-y-2">
                    <h4 className="text-[11px] font-mono uppercase tracking-wider text-slate-400">
                      Top-5 Model Candidates:
                    </h4>
                    <div className="space-y-1.5 font-mono text-[11px]">
                      {compareResult.cnn.top5.map((candidate, idx) => (
                        <div key={idx} className="p-2 rounded bg-slate-900/60 border border-slate-800/80 flex items-center justify-between gap-2">
                          <div className="truncate flex items-center gap-1.5 min-w-0">
                            <span className="text-slate-500 shrink-0">#{idx + 1}</span>
                            <span className="text-slate-200 truncate">
                              [{candidate.class_id}] {candidate.class_name}
                            </span>
                          </div>
                          <div className="flex items-center gap-2 shrink-0">
                            <div className="w-16 h-1.5 bg-slate-800 rounded-full overflow-hidden hidden sm:block">
                              <div
                                className="h-full bg-brand-400 rounded-full"
                                style={{ width: `${Math.min(100, candidate.percentage)}%` }}
                              />
                            </div>
                            <span className="text-slate-300 font-bold w-12 text-right">
                              {candidate.percentage.toFixed(1)}%
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>

                {/* Right Card: YOLO11n-cls */}
                <div className="bg-slate-950/70 border border-amber-500/30 rounded-xl p-5 shadow-lg space-y-4">
                  {/* Card Header */}
                  <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                    <div>
                      <div className="flex items-center gap-1.5">
                        <span className="w-2.5 h-2.5 rounded-full bg-amber-400 animate-pulse" />
                        <h3 className="text-sm font-bold text-amber-300 font-mono">YOLO11n-cls</h3>
                      </div>
                      <p className="text-[10px] text-slate-400 font-mono mt-0.5">
                        Resolution: {compareResult.yolo.input_resolution} RGB Letterboxed
                      </p>
                    </div>

                    <div className="text-right">
                      <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-amber-950 text-amber-300 border border-amber-800">
                        {compareResult.yolo.latency_ms} ms CPU
                      </span>
                    </div>
                  </div>

                  {/* Primary Prediction */}
                  <div className="p-3.5 bg-slate-900/80 rounded-lg border border-slate-800/80 space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-[10px] uppercase font-mono text-slate-400">Predicted Class:</span>
                      <span className={`text-[10px] font-mono px-2 py-0.5 rounded border ${getCategoryBadgeClass(compareResult.yolo.category)}`}>
                        {compareResult.yolo.category}
                      </span>
                    </div>

                    <div className="text-lg font-bold text-white tracking-tight">
                      Class {compareResult.yolo.predicted_class_id}: {compareResult.yolo.predicted_class_name}
                    </div>

                    {/* Ground truth verification badge (Strictly when supplied) */}
                    {compareResult.yolo.is_correct !== null && (
                      <div className="pt-1">
                        {compareResult.yolo.is_correct ? (
                          <div className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-800 text-[11px] font-mono font-semibold">
                            <CheckCircle2 className="w-3.5 h-3.5" /> Correct Prediction (Matches Ground Truth)
                          </div>
                        ) : (
                          <div className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-rose-950 text-rose-300 border border-rose-800 text-[11px] font-mono font-semibold">
                            <XCircle className="w-3.5 h-3.5" /> Incorrect Prediction (Differs from Ground Truth)
                          </div>
                        )}
                      </div>
                    )}

                    {/* Confidence Progress */}
                    <div className="space-y-1 pt-1">
                      <div className="flex items-center justify-between text-xs font-mono">
                        <span className="text-slate-400">Confidence Score:</span>
                        <span className="font-bold text-amber-300">{compareResult.yolo.confidence_percentage}%</span>
                      </div>
                      <div className="h-2 w-full bg-slate-800 rounded-full overflow-hidden">
                        <div
                          className="h-full bg-gradient-to-r from-amber-500 to-orange-400 transition-all duration-500 rounded-full"
                          style={{ width: `${Math.min(100, compareResult.yolo.confidence_percentage)}%` }}
                        />
                      </div>
                    </div>
                  </div>

                  {/* Top-5 Predictions List */}
                  <div className="space-y-2">
                    <h4 className="text-[11px] font-mono uppercase tracking-wider text-slate-400">
                      Top-5 Model Candidates:
                    </h4>
                    <div className="space-y-1.5 font-mono text-[11px]">
                      {compareResult.yolo.top5.map((candidate, idx) => (
                        <div key={idx} className="p-2 rounded bg-slate-900/60 border border-slate-800/80 flex items-center justify-between gap-2">
                          <div className="truncate flex items-center gap-1.5 min-w-0">
                            <span className="text-slate-500 shrink-0">#{idx + 1}</span>
                            <span className="text-slate-200 truncate">
                              [{candidate.class_id}] {candidate.class_name}
                            </span>
                          </div>
                          <div className="flex items-center gap-2 shrink-0">
                            <div className="w-16 h-1.5 bg-slate-800 rounded-full overflow-hidden hidden sm:block">
                              <div
                                className="h-full bg-amber-400 rounded-full"
                                style={{ width: `${Math.min(100, candidate.percentage)}%` }}
                              />
                            </div>
                            <span className="text-slate-300 font-bold w-12 text-right">
                              {candidate.percentage.toFixed(1)}%
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Additional Metrics Table */}
      <div className="bg-slate-900/70 border border-slate-800 rounded-xl overflow-hidden shadow-md">
        <div className="px-5 py-3.5 bg-slate-900/90 border-b border-slate-800 flex items-center justify-between">
          <h3 className="text-xs font-semibold text-slate-300 uppercase tracking-wider font-mono flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-brand-400" /> Detailed Benchmark Metrics Matrix
          </h3>
          <span className="text-[11px] text-slate-500 font-mono">12,630 Unseen Samples</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-950/60 text-slate-400 font-mono text-[11px] border-b border-slate-800">
              <tr>
                <th className="py-2.5 px-4 font-semibold">Evaluation Metric</th>
                <th className="py-2.5 px-4 font-semibold text-brand-400">TrafficSignCNN (48×48)</th>
                <th className="py-2.5 px-4 font-semibold text-amber-400">YOLO11n-cls (64×64)</th>
                <th className="py-2.5 px-4 font-semibold text-slate-300">Advantage</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono text-[11px]">
              <tr className="hover:bg-slate-800/30">
                <td className="py-2 px-4 text-slate-300 font-sans font-medium">Top-1 Accuracy</td>
                <td className="py-2 px-4 font-bold text-emerald-400">98.38%</td>
                <td className="py-2 px-4 text-slate-300">86.64%</td>
                <td className="py-2 px-4 text-emerald-400 font-semibold">+11.74% (CNN)</td>
              </tr>
              <tr className="hover:bg-slate-800/30">
                <td className="py-2 px-4 text-slate-300 font-sans font-medium">Top-5 Accuracy</td>
                <td className="py-2 px-4 font-bold text-emerald-400">99.83%</td>
                <td className="py-2 px-4 text-slate-300">99.05%</td>
                <td className="py-2 px-4 text-slate-400">+0.78% (CNN)</td>
              </tr>
              <tr className="hover:bg-slate-800/30">
                <td className="py-2 px-4 text-slate-300 font-sans font-medium">Macro F1-Score</td>
                <td className="py-2 px-4 font-bold text-emerald-400">97.60%</td>
                <td className="py-2 px-4 text-slate-300">79.11%</td>
                <td className="py-2 px-4 text-emerald-400 font-semibold">+18.49% (CNN)</td>
              </tr>
              <tr className="hover:bg-slate-800/30">
                <td className="py-2 px-4 text-slate-300 font-sans font-medium">Weighted F1-Score</td>
                <td className="py-2 px-4 font-bold text-emerald-400">98.38%</td>
                <td className="py-2 px-4 text-slate-300">86.31%</td>
                <td className="py-2 px-4 text-emerald-400 font-semibold">+12.07% (CNN)</td>
              </tr>
              <tr className="hover:bg-slate-800/30">
                <td className="py-2 px-4 text-slate-300 font-sans font-medium">Directional Mirror Confusions</td>
                <td className="py-2 px-4 font-bold text-emerald-400">0</td>
                <td className="py-2 px-4 text-rose-400 font-bold">285</td>
                <td className="py-2 px-4 text-emerald-400 font-semibold">Orientation Preserved</td>
              </tr>
              <tr className="hover:bg-slate-800/30">
                <td className="py-2 px-4 text-slate-300 font-sans font-medium">Clean Photographic (N=600)</td>
                <td className="py-2 px-4 font-bold text-emerald-400">98.50%</td>
                <td className="py-2 px-4 text-slate-300">86.50%</td>
                <td className="py-2 px-4 text-emerald-400">+12.00% (CNN)</td>
              </tr>
              <tr className="hover:bg-slate-800/30">
                <td className="py-2 px-4 text-slate-300 font-sans font-medium">Motion Blur Robustness (N=600)</td>
                <td className="py-2 px-4 font-bold text-emerald-400">78.50%</td>
                <td className="py-2 px-4 text-slate-300">49.80%</td>
                <td className="py-2 px-4 text-emerald-400 font-semibold">+28.70% (CNN)</td>
              </tr>
              <tr className="hover:bg-slate-800/30">
                <td className="py-2 px-4 text-slate-300 font-sans font-medium">Sensor Noise Robustness (N=600)</td>
                <td className="py-2 px-4 font-bold text-emerald-400">87.70%</td>
                <td className="py-2 px-4 text-slate-300">52.00%</td>
                <td className="py-2 px-4 text-emerald-400 font-semibold">+35.70% (CNN)</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* Benchmark Figures Gallery (Requirements 2, 3, 5, 6) */}
      <div className="space-y-6">
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <div>
            <h2 className="text-lg font-bold text-white tracking-tight flex items-center gap-2">
              <Layers className="w-5 h-5 text-brand-400" /> Empirical Benchmark Visualizations
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Actual high-resolution benchmark plots generated from genuine experimental data. Click any image to view full screen.
            </p>
          </div>
          <span className="text-xs text-slate-500 font-mono hidden sm:inline-block">5 Visual Artifacts</span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {figures.map((fig) => (
            <div 
              key={fig.id} 
              className={`bg-slate-900/90 border border-slate-800 rounded-xl overflow-hidden shadow-lg flex flex-col transition hover:border-slate-700 ${fig.id === 'fig2' ? 'lg:col-span-2' : ''}`}
            >
              {/* Card Header */}
              <div className="p-4 border-b border-slate-800 flex items-center justify-between gap-3 bg-slate-950/40">
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-xs font-bold text-brand-400">{fig.figNumber}:</span>
                    <h3 className="text-sm font-bold text-white truncate">{fig.title}</h3>
                  </div>
                  <p className="text-[11px] text-slate-400 truncate mt-0.5">{fig.subtitle}</p>
                </div>
                <span className={`text-[10px] font-mono px-2 py-0.5 rounded border shrink-0 font-medium ${fig.badgeColor}`}>
                  {fig.badge}
                </span>
              </div>

              {/* Clickable Image Container */}
              <div 
                onClick={() => setSelectedFigure(fig)}
                className="relative bg-white cursor-pointer group overflow-hidden border-b border-slate-800"
              >
                <img 
                  src={fig.imageSrc} 
                  alt={fig.title}
                  className="w-full object-contain max-h-[360px] md:max-h-[420px] transition-transform duration-300 group-hover:scale-[1.01]"
                  loading="lazy"
                />
                <div className="absolute inset-0 bg-slate-950/0 group-hover:bg-slate-950/30 transition-colors flex items-center justify-center">
                  <div className="opacity-0 group-hover:opacity-100 transition-opacity bg-slate-900/90 text-white px-3 py-1.5 rounded-lg border border-slate-700 shadow-xl text-xs font-medium flex items-center gap-1.5">
                    <Maximize2 className="w-3.5 h-3.5 text-brand-400" />
                    <span>Click to Enlarge</span>
                  </div>
                </div>
              </div>

              {/* Card Footer / Explanation */}
              <div className="p-4 space-y-3 bg-slate-900/60 mt-auto">
                <p className="text-xs text-slate-300 leading-relaxed">
                  {fig.explanation}
                </p>
                <div className="p-2.5 rounded-lg bg-slate-950/80 border border-slate-800 text-[11px] flex items-start gap-2">
                  <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
                  <span className="text-slate-300">
                    <strong className="text-slate-100 font-semibold">Key Takeaway:</strong> {fig.keyTakeaway}
                  </span>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Academic Disclosures & Review Notes */}
      <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-5 space-y-4">
        <h3 className="text-sm font-bold text-white flex items-center gap-2">
          <Info className="w-4 h-4 text-brand-400" /> Academic Review Disclosures & Methodology Notes
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs text-slate-300 leading-relaxed">
          <div className="p-3.5 bg-slate-950/60 rounded-lg border border-slate-800/80 space-y-2">
            <div className="font-semibold text-slate-200">1. Experimental Baseline Scope</div>
            <p>
              This benchmark contrasts the production TrafficSignCNN checkpoint against a 3-epoch CPU fine-tuned YOLO11n-cls model. While YOLO achieved 92.1% validation Top-1 in 3 epochs, GPU-based extended fine-tuning (e.g., 20–50 epochs) could narrow the accuracy gap.
            </p>
          </div>
          <div className="p-3.5 bg-slate-950/60 rounded-lg border border-slate-800/80 space-y-2">
            <div className="font-semibold text-slate-200">2. Augmentation & Directional Signs</div>
            <p>
              Standard computer vision augmentations include horizontal reflection (<code className="text-amber-400 font-mono text-[10px]">fliplr=0.5</code>). In traffic signs, horizontal flipping swaps directional semantics (e.g., Left Curve becomes Right Curve), contributing to 285 observed mirror misclassifications in YOLO.
            </p>
          </div>
          <div className="p-3.5 bg-slate-950/60 rounded-lg border border-slate-800/80 space-y-2">
            <div className="font-semibold text-slate-200">3. Resolution & Preprocessing</div>
            <p>
              TrafficSignCNN operates on 48×48 RGB tensors with standardized GTSRB channel normalization. YOLO11n-cls operates on 64×64 RGB images preprocessed via Ultralytics letterboxing and [0, 1] intensity scaling.
            </p>
          </div>
          <div className="p-3.5 bg-slate-950/60 rounded-lg border border-slate-800/80 space-y-2">
            <div className="font-semibold text-slate-200">4. Environmental Dataset Resolution</div>
            <p>
              Both models scored 20.9% on the legacy synthetic folder (<code className="text-slate-400 font-mono text-[10px]">val_clear</code>) because multiple classes share identical PIL drawing fallbacks. On 600 real photographic signs, both models score 98.5% and 86.5% respectively.
            </p>
          </div>
        </div>
      </div>

      {/* Lightbox Modal */}
      {selectedFigure && (
        <div 
          onClick={() => setSelectedFigure(null)}
          className="fixed inset-0 z-50 bg-slate-950/85 backdrop-blur-md p-4 md:p-8 flex items-center justify-center animate-in fade-in duration-200"
        >
          <div 
            onClick={(e) => e.stopPropagation()}
            className="bg-slate-900 border border-slate-700/80 rounded-2xl max-w-5xl w-full max-h-[92vh] flex flex-col overflow-hidden shadow-2xl"
          >
            {/* Modal Header */}
            <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between bg-slate-950/60">
              <div>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-xs font-bold text-brand-400">{selectedFigure.figNumber}:</span>
                  <h3 className="text-base font-bold text-white">{selectedFigure.title}</h3>
                </div>
                <p className="text-xs text-slate-400 mt-0.5">{selectedFigure.subtitle}</p>
              </div>
              <button 
                onClick={() => setSelectedFigure(null)}
                className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition"
                title="Close (Esc)"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Modal Body / Image */}
            <div className="p-4 bg-white flex-1 overflow-auto flex items-center justify-center min-h-[300px]">
              <img 
                src={selectedFigure.imageSrc} 
                alt={selectedFigure.title}
                className="max-w-full max-h-[65vh] object-contain"
              />
            </div>

            {/* Modal Footer */}
            <div className="px-6 py-4 border-t border-slate-800 bg-slate-950/60 space-y-1.5">
              <p className="text-xs text-slate-300">
                {selectedFigure.explanation}
              </p>
              <div className="text-xs text-brand-300 flex items-center gap-1.5 font-medium">
                <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                <span>{selectedFigure.keyTakeaway}</span>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default BenchmarkPage;