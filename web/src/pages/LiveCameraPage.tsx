import React, { useState, useRef, useEffect, useCallback } from 'react';
import {
  Video, VideoOff, Camera, RefreshCw, AlertCircle, Play, Square,
  Settings2, Activity, CheckCircle2, Cpu, Sparkles, Layers,
  ShieldCheck, AlertTriangle, ArrowRight, X,
  Volume2, VolumeX, Mic, MicOff
} from 'lucide-react';
import { api, createLiveWebSocket } from '../api/client';
import { FourViewComparison } from '../components/FourViewComparison';

// ─── Types ───────────────────────────────────────────────────────────────────

interface BoundingBox {
  x: number;
  y: number;
  w: number;
  h: number;
  frame_width: number;
  frame_height: number;
}

interface Detection {
  sign_detected: boolean;
  bounding_box: BoundingBox | null;
  class_id: number;
  class_name: string;
  category: string;
  confidence: number;
  confidence_percentage: number;
  top5: Array<{ class_name: string; percentage: number; probability: number }>;
  readability_warning: string | null;
  cropped_sign_base64: string | null;
  entropy?: number;
  margin?: number;
  detection_method?: string;
}

interface LivePrediction {
  status: string;
  signs_count?: number;
  detections?: Detection[];
  frame_skipped: boolean;
  latency_ms: number;
  // backward-compat fields
  sign_detected: boolean;
  bounding_box: BoundingBox | null;
  prediction?: {
    class_id: number;
    class_name: string;
    category?: string;
    confidence: number;
    confidence_percentage?: number;
    entropy?: number;
    margin?: number;
    top5?: Array<{ class_name: string; percentage: number; probability: number }>;
  };
  class_name?: string;
  confidence?: number;
  readability_warning?: string;
  image_quality?: { readability_score: number };
  cropped_sign_base64?: string;
  detection_method?: string;
}

// ─── Helpers ─────────────────────────────────────────────────────────────────

/** Normalize any backend response to a Detection[] array */
function normalizeDetections(pred: LivePrediction): Detection[] {
  if (pred.status === 'NOT_A_TRAFFIC_SIGN' || (pred as any).is_traffic_sign === false) {
    return [];
  }
  if (pred.detections && pred.detections.length > 0) {
    return pred.detections.filter(d => d.sign_detected !== false && d.class_id !== undefined && d.class_id !== null);
  }
  // Backward-compat: wrap single prediction
  if (pred.prediction && pred.sign_detected !== false) {
    const p = pred.prediction;
    return [{
      sign_detected: true,
      bounding_box: pred.bounding_box,
      class_id: p.class_id,
      class_name: p.class_name,
      category: p.category || 'General',
      confidence: p.confidence,
      confidence_percentage: p.confidence_percentage ?? p.confidence * 100,
      top5: p.top5 || [],
      readability_warning: pred.readability_warning || null,
      cropped_sign_base64: pred.cropped_sign_base64 || null,
      entropy: p.entropy,
      margin: p.margin,
      detection_method: pred.detection_method,
    }];
  }
  return [];
}

/** Box color by rank (0=green, 1=yellow, 2=cyan, rest=orange) */
const BOX_COLORS = ['#34d399', '#fbbf24', '#22d3ee', '#f97316'];

function boxColor(i: number): string {
  return BOX_COLORS[Math.min(i, BOX_COLORS.length - 1)];
}

// ─── Component ───────────────────────────────────────────────────────────────

export const LiveCameraPage: React.FC = () => {
  // Camera state
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);        // hidden capture canvas
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null); // visible bounding-box canvas
  const rafRef = useRef<number | null>(null);

  const [streamActive, setStreamActive] = useState<boolean>(false);
  const [continuousActive, setContinuousActive] = useState<boolean>(false);
  const [fps, setFps] = useState<number>(2);
  const [useWebSocket, setUseWebSocket] = useState<boolean>(false);
  const [latestPrediction, setLatestPrediction] = useState<LivePrediction | null>(null);
  const [latency, setLatency] = useState<number>(0);
  const [processedCount, setProcessedCount] = useState<number>(0);
  const [skippedCount, setSkippedCount] = useState<number>(0);
  const [error, setError] = useState<string | null>(null);
  const [lastTimestamp, setLastTimestamp] = useState<string>('');

  // Two-Branch comparison
  const [inspectComparison, setInspectComparison] = useState<any | null>(null);
  const [inspectLoading, setInspectLoading] = useState<boolean>(false);

  // Refs
  const wsRef = useRef<WebSocket | null>(null);
  const intervalRef = useRef<any>(null);
  const isProcessingRef = useRef<boolean>(false);
  const detectionsRef = useRef<Detection[]>([]);    // shared with rAF loop

  // ── TTS / Voice state ──────────────────────────────────────────────────────
  const [voiceEnabled, setVoiceEnabled] = useState<boolean>(true);
  const [muted, setMuted] = useState<boolean>(false);
  const [volume, setVolume] = useState<number>(0.9);
  const [lastAnnouncementTime, setLastAnnouncementTime] = useState<number>(0);
  const [lastAnnouncedClassId, setLastAnnouncedClassId] = useState<number | null>(null);
  const [lastAnnouncedConf, setLastAnnouncedConf] = useState<number>(0);
  const [lastAnnouncementLabel, setLastAnnouncementLabel] = useState<string>('');

  // Keep voice state in refs so rAF/interval callbacks always see latest values
  const voiceEnabledRef = useRef(voiceEnabled);
  const mutedRef = useRef(muted);
  const volumeRef = useRef(volume);
  const lastAnnouncementTimeRef = useRef(lastAnnouncementTime);
  const lastAnnouncedClassIdRef = useRef(lastAnnouncedClassId);
  const lastAnnouncedConfRef = useRef(lastAnnouncedConf);

  useEffect(() => { voiceEnabledRef.current = voiceEnabled; }, [voiceEnabled]);
  useEffect(() => { mutedRef.current = muted; }, [muted]);
  useEffect(() => { volumeRef.current = volume; }, [volume]);
  useEffect(() => { lastAnnouncementTimeRef.current = lastAnnouncementTime; }, [lastAnnouncementTime]);
  useEffect(() => { lastAnnouncedClassIdRef.current = lastAnnouncedClassId; }, [lastAnnouncedClassId]);
  useEffect(() => { lastAnnouncedConfRef.current = lastAnnouncedConf; }, [lastAnnouncedConf]);

  // ── TTS helper ─────────────────────────────────────────────────────────────
  const speak = useCallback((text: string) => {
    if (!voiceEnabledRef.current || mutedRef.current) return;
    if (typeof window === 'undefined' || !window.speechSynthesis) return;
    window.speechSynthesis.cancel();
    const utt = new SpeechSynthesisUtterance(text);
    utt.lang = 'en-US';
    utt.volume = volumeRef.current;
    utt.rate = 0.9;
    window.speechSynthesis.speak(utt);
  }, []);

  // ── TTS announcement logic ──────────────────────────────────────────────────
  const announceDetections = useCallback((detections: Detection[]) => {
    if (!voiceEnabledRef.current || mutedRef.current) return;
    if (detections.length === 0) return;

    const primary = detections[0]; // highest-confidence
    const now = Date.now();
    const cooldownMs = 3000;

    const sameClass = primary.class_id === lastAnnouncedClassIdRef.current;
    const confJump = Math.abs(primary.confidence - lastAnnouncedConfRef.current) > 0.20;
    const cooledDown = (now - lastAnnouncementTimeRef.current) >= cooldownMs;

    // Determine if we should announce
    const shouldAnnounce = !sameClass || (sameClass && confJump && cooledDown) || (!sameClass && cooledDown);
    if (!shouldAnnounce) return;

    let text: string;
    if (detections.length > 1) {
      const names = detections.map(d => d.class_name).join(', ');
      text = `Multiple signs detected: ${names}`;
    } else if (primary.confidence < 0.60) {
      text = 'Traffic sign detected, but recognition is uncertain';
    } else {
      text = primary.class_name;
    }

    speak(text);
    setLastAnnouncementTime(now);
    setLastAnnouncedClassId(primary.class_id);
    setLastAnnouncedConf(primary.confidence);
    setLastAnnouncementLabel(text);
  }, [speak]);

  // ── Camera ─────────────────────────────────────────────────────────────────
  const startCamera = async () => {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'environment' }
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.play();
        setStreamActive(true);
      }
    } catch (err: any) {
      setError(`Camera access error: ${err.message || 'Permission denied'}`);
      setStreamActive(false);
    }
  };

  const stopCamera = () => {
    stopContinuous();
    if (videoRef.current && videoRef.current.srcObject) {
      const stream = videoRef.current.srcObject as MediaStream;
      stream.getTracks().forEach((t) => t.stop());
      videoRef.current.srcObject = null;
    }
    setStreamActive(false);
    detectionsRef.current = [];
  };

  // ── Frame capture ──────────────────────────────────────────────────────────
  const grabCurrentFrame = (): string | null => {
    if (!videoRef.current || !canvasRef.current) return null;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (video.videoWidth === 0 || video.videoHeight === 0) return null;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.85);
  };

  // ── Handle prediction response ─────────────────────────────────────────────
  const handlePrediction = useCallback((pred: LivePrediction, elapsedMs?: number) => {
    if (pred.frame_skipped) {
      setSkippedCount((p) => p + 1);
    } else {
      setProcessedCount((p) => p + 1);
    }
    if (elapsedMs !== undefined) setLatency(elapsedMs);
    else if (pred.latency_ms) setLatency(Math.round(pred.latency_ms));

    setLatestPrediction(pred);
    setLastTimestamp(new Date().toLocaleTimeString());

    const dets = normalizeDetections(pred);
    detectionsRef.current = dets;
    if (dets.length > 0) announceDetections(dets);
  }, [announceDetections]);

  // ── Process a single frame (REST) ──────────────────────────────────────────
  const processFrame = async () => {
    if (isProcessingRef.current) return;
    const frameBase64 = grabCurrentFrame();
    if (!frameBase64) return;

    isProcessingRef.current = true;
    const startT = performance.now();

    try {
      if (useWebSocket && wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
        wsRef.current.send(JSON.stringify({ type: 'frame', image_base64: frameBase64 }));
        // Response will come via onmessage; latency measured there
      } else {
        // Use new live-detect endpoint, fall back to /api/camera/frame
        let res: any;
        try {
          res = await fetch(
            (localStorage.getItem('backend_url') || '') + '/api/camera/live-detect',
            {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ image_base64: frameBase64, source: 'camera' })
            }
          );
          if (!res.ok) throw new Error('live-detect unavailable');
          res = await res.json();
        } catch {
          res = await api.processCameraFrame({ image_base64: frameBase64, source: 'camera' });
        }
        const elapsed = Math.round(performance.now() - startT);
        handlePrediction(res as LivePrediction, elapsed);
      }
    } catch (err: any) {
      console.error('Frame processing failed:', err);
      setError(`Inference failed: ${err.message}`);
    } finally {
      isProcessingRef.current = false;
    }
  };

  // ── Continuous streaming ───────────────────────────────────────────────────
  const startContinuous = () => {
    if (!streamActive) { setError('Please start camera first.'); return; }
    setContinuousActive(true);
    const intervalMs = Math.round(1000 / fps);
    intervalRef.current = setInterval(processFrame, intervalMs);
  };

  const stopContinuous = () => {
    if (intervalRef.current) { clearInterval(intervalRef.current); intervalRef.current = null; }
    setContinuousActive(false);
  };

  // ── Capture & Compare (2-Branch) ───────────────────────────────────────────
  const captureAndCompare = async () => {
    const frameBase64 = grabCurrentFrame();
    if (!frameBase64) { setError('No camera frame available to capture.'); return; }
    setInspectLoading(true);
    setError(null);
    try {
      const res = await api.predictJson({ image_base64: frameBase64, enhance: true, source: 'camera_snapshot' });
      setInspectComparison(res);
    } catch (err: any) {
      setError(`Failed to run dual-branch comparison: ${err.message}`);
    } finally {
      setInspectLoading(false);
    }
  };

  // ── WebSocket setup ────────────────────────────────────────────────────────
  useEffect(() => {
    if (useWebSocket && streamActive) {
      try {
        const ws = createLiveWebSocket();
        const wsStartTime = performance.now();
        ws.onopen = () => console.log('[WebSocket] Live stream connected');
        ws.onmessage = (event) => {
          try {
            const data = JSON.parse(event.data) as any;
            if (data.type === 'prediction') {
              const elapsed = Math.round(performance.now() - wsStartTime);
              handlePrediction(data as LivePrediction, data.latency_ms ? undefined : elapsed);
            }
          } catch (e) { console.error(e); }
        };
        wsRef.current = ws;
      } catch (err) {
        console.error('WebSocket connection failed:', err);
      }
    }
    return () => {
      if (wsRef.current) { wsRef.current.close(); wsRef.current = null; }
    };
  }, [useWebSocket, streamActive, handlePrediction]);

  // ── Cleanup on unmount ─────────────────────────────────────────────────────
  useEffect(() => {
    return () => {
      stopCamera();
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, []);

  // ── Bounding-box overlay rAF loop ──────────────────────────────────────────
  useEffect(() => {
    const drawOverlay = () => {
      rafRef.current = requestAnimationFrame(drawOverlay);

      const canvas = overlayCanvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      // Keep canvas size in sync with its CSS display size
      const rect = canvas.getBoundingClientRect();
      if (canvas.width !== rect.width || canvas.height !== rect.height) {
        canvas.width = rect.width;
        canvas.height = rect.height;
      }

      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const dets = detectionsRef.current;

      if (!streamActive || dets.length === 0) {
        // Draw dashed reticle guide
        if (streamActive) {
          const cx = canvas.width / 2;
          const cy = canvas.height / 2;
          const rw = Math.min(canvas.width * 0.35, 200);
          const rh = rw;
          ctx.save();
          ctx.strokeStyle = 'rgba(148,163,184,0.5)';
          ctx.lineWidth = 2;
          ctx.setLineDash([8, 6]);
          ctx.strokeRect(cx - rw / 2, cy - rh / 2, rw, rh);
          ctx.setLineDash([]);
          // Corner accents
          const cl = 14;
          ctx.strokeStyle = 'rgba(203,213,225,0.7)';
          ctx.lineWidth = 2.5;
          [[cx - rw / 2, cy - rh / 2, 1, 1], [cx + rw / 2, cy - rh / 2, -1, 1],
           [cx - rw / 2, cy + rh / 2, 1, -1], [cx + rw / 2, cy + rh / 2, -1, -1]]
            .forEach(([x, y, dx, dy]) => {
              ctx.beginPath();
              ctx.moveTo(x as number, (y as number) + (dy as number) * cl);
              ctx.lineTo(x as number, y as number);
              ctx.lineTo((x as number) + (dx as number) * cl, y as number);
              ctx.stroke();
            });
          ctx.font = '11px monospace';
          ctx.fillStyle = 'rgba(203,213,225,0.6)';
          ctx.textAlign = 'center';
          ctx.fillText('Reticle Zone', cx, cy - rh / 2 - 6);
          ctx.restore();
        }
        return;
      }

      // Draw bounding boxes for each detection
      dets.forEach((det, i) => {
        const bbox = det.bounding_box;
        if (!bbox || !bbox.frame_width || !bbox.frame_height) return;

        const sx = canvas.width / bbox.frame_width;
        const sy = canvas.height / bbox.frame_height;
        const bx = bbox.x * sx;
        const by = bbox.y * sy;
        const bw = bbox.w * sx;
        const bh = bbox.h * sy;

        const color = boxColor(i);
        const label = `${det.class_name} ${(det.confidence * 100).toFixed(0)}%`;

        ctx.save();

        // Box fill (semi-transparent)
        ctx.fillStyle = color + '18';
        ctx.fillRect(bx, by, bw, bh);

        // Box stroke
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.5;
        ctx.strokeRect(bx, by, bw, bh);

        // Label background
        ctx.font = 'bold 12px system-ui, sans-serif';
        const tw = ctx.measureText(label).width;
        const lh = 18;
        const lpad = 5;
        const labelY = by > lh + 4 ? by - lh - 2 : by + lh + 2;
        ctx.fillStyle = 'rgba(15,23,42,0.82)';
        ctx.fillRect(bx, labelY - lh + 2, tw + lpad * 2, lh + 2);

        // Label text
        ctx.fillStyle = '#ffffff';
        ctx.textBaseline = 'middle';
        ctx.fillText(label, bx + lpad, labelY - lh / 2 + 3);

        ctx.restore();
      });
    };

    rafRef.current = requestAnimationFrame(drawOverlay);
    return () => { if (rafRef.current) cancelAnimationFrame(rafRef.current); };
  }, [streamActive]);

  // ── Derived values ─────────────────────────────────────────────────────────
  const detections = latestPrediction ? normalizeDetections(latestPrediction) : [];
  const primaryDet = detections[0] ?? null;
  const hasSign = detections.length > 0;

  // ─── Render ───────────────────────────────────────────────────────────────

  return (
    <div className="space-y-6">
      {/* ── Header ── */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Real-Time Camera Recognition</h1>
          <p className="text-xs text-slate-400 mt-1">
            Live camera traffic sign detection · multi-sign bounding boxes · TTS voice announcements
          </p>
        </div>

        {/* Status badges */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="px-2.5 py-1 rounded-lg bg-slate-900 border border-slate-800 text-[11px] font-mono flex items-center space-x-1.5">
            <span className={`w-2 h-2 rounded-full ${streamActive ? 'bg-emerald-400 animate-pulse' : 'bg-slate-600'}`} />
            <span className="text-slate-300">Camera: {streamActive ? 'Active' : 'Inactive'}</span>
          </div>
          <div className="px-2.5 py-1 rounded-lg bg-slate-900 border border-slate-800 text-[11px] font-mono flex items-center space-x-1.5">
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
            <span className="text-slate-300">Model: v1.0.0 (98.38%)</span>
          </div>
          <div className="px-2.5 py-1 rounded-lg bg-slate-900 border border-slate-800 text-[11px] font-mono flex items-center space-x-1.5">
            {voiceEnabled && !muted
              ? <Volume2 className="w-3.5 h-3.5 text-brand-400" />
              : <VolumeX className="w-3.5 h-3.5 text-slate-500" />}
            <span className="text-slate-300">
              Voice: {voiceEnabled ? (muted ? 'Muted' : 'ON') : 'OFF'}
            </span>
          </div>
        </div>
      </div>

      {/* ── Main 2-col grid ── */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">

        {/* ── Left 2 cols: Viewfinder ── */}
        <div className="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <div className="flex items-center space-x-2">
              <span className={`w-2.5 h-2.5 rounded-full ${streamActive ? 'bg-emerald-500 animate-pulse' : 'bg-slate-600'}`} />
              <h2 className="text-sm font-semibold text-slate-200">
                {streamActive ? (continuousActive ? 'Continuous Live Recognition Active' : 'Camera Ready (Paused)') : 'Camera Inactive'}
              </h2>
            </div>
            <div className="flex items-center space-x-2">
              {streamActive ? (
                <button
                  onClick={stopCamera}
                  className="px-3 py-1 bg-rose-950/60 hover:bg-rose-900 text-rose-300 rounded-lg text-xs font-medium border border-rose-800/80 transition flex items-center space-x-1"
                >
                  <VideoOff className="w-3.5 h-3.5" />
                  <span>Stop Camera</span>
                </button>
              ) : (
                <button
                  onClick={startCamera}
                  className="px-3 py-1 bg-brand-600 hover:bg-brand-500 text-white rounded-lg text-xs font-medium shadow-md shadow-brand-600/20 transition flex items-center space-x-1"
                >
                  <Video className="w-3.5 h-3.5" />
                  <span>Start Camera</span>
                </button>
              )}
            </div>
          </div>

          {/* Viewfinder */}
          <div className="relative aspect-video bg-slate-950 rounded-xl border border-slate-800 overflow-hidden flex items-center justify-center">
            <video
              ref={videoRef}
              playsInline
              muted
              className={`w-full h-full object-cover ${!streamActive ? 'hidden' : ''}`}
            />
            {/* Hidden capture canvas */}
            <canvas ref={canvasRef} className="hidden" />

            {/* Overlay canvas for bounding boxes */}
            {streamActive && (
              <canvas
                ref={overlayCanvasRef}
                className="absolute top-0 left-0 w-full h-full pointer-events-none"
                style={{ zIndex: 10 }}
              />
            )}

            {/* Camera inactive placeholder */}
            {!streamActive && (
              <div className="text-center space-y-3 p-6 text-slate-500">
                <Camera className="w-12 h-12 mx-auto text-slate-600" />
                <div className="text-xs font-medium">Click "Start Camera" above to grant webcam permission</div>
              </div>
            )}

            {/* Live telemetry overlay */}
            {streamActive && (
              <div className="absolute bottom-3 left-3 bg-slate-950/80 backdrop-blur border border-slate-800 rounded-lg px-2.5 py-1 text-[11px] font-mono text-slate-300 flex items-center space-x-3" style={{ zIndex: 20 }}>
                <span className="flex items-center space-x-1">
                  <Activity className="w-3 h-3 text-brand-400" />
                  <span>Latency: <strong className="text-emerald-400">{latency} ms</strong></span>
                </span>
                <span>•</span>
                <span>FPS: <strong className="text-slate-100">{fps}</strong></span>
                <span>•</span>
                <span>Frames: <strong className="text-brand-300">{processedCount}</strong></span>
                {skippedCount > 0 && (
                  <>
                    <span>•</span>
                    <span className="text-slate-400">Skip: <strong className="text-amber-400">{skippedCount}</strong></span>
                  </>
                )}
                {hasSign && primaryDet && (
                  <>
                    <span>•</span>
                    <span className="text-emerald-400 font-bold">{detections.length} sign{detections.length > 1 ? 's' : ''}</span>
                  </>
                )}
              </div>
            )}
          </div>

          {/* Controls bar */}
          <div className="flex flex-wrap items-center justify-between gap-3 p-3 bg-slate-950/60 rounded-xl border border-slate-800 text-xs">
            <div className="flex items-center space-x-4">
              {/* FPS selector */}
              <div className="flex items-center space-x-1.5">
                <span className="text-slate-400">Rate:</span>
                <select
                  value={fps}
                  onChange={(e) => {
                    const newFps = Number(e.target.value);
                    setFps(newFps);
                    if (continuousActive) { stopContinuous(); setTimeout(startContinuous, 100); }
                  }}
                  className="bg-slate-900 border border-slate-700 text-slate-200 rounded px-2 py-1 text-xs font-mono"
                >
                  <option value={1}>1 FPS (Saver)</option>
                  <option value={2}>2 FPS (Balanced)</option>
                  <option value={5}>5 FPS (Fast)</option>
                </select>
              </div>

              {/* WebSocket toggle */}
              <label className="flex items-center space-x-1.5 cursor-pointer text-slate-300">
                <input
                  type="checkbox"
                  checked={useWebSocket}
                  onChange={(e) => setUseWebSocket(e.target.checked)}
                  className="rounded bg-slate-800 border-slate-700 text-brand-600 focus:ring-0"
                />
                <span>WebSocket</span>
              </label>

              {/* Voice controls */}
              <div className="flex items-center space-x-1.5">
                <button
                  onClick={() => setVoiceEnabled((v) => !v)}
                  className={`px-2 py-1 rounded-lg text-xs font-medium border transition flex items-center space-x-1 ${
                    voiceEnabled
                      ? 'bg-brand-700 border-brand-600 text-white'
                      : 'bg-slate-800 border-slate-700 text-slate-400'
                  }`}
                  title="Toggle voice announcements"
                >
                  {voiceEnabled ? <Mic className="w-3 h-3" /> : <MicOff className="w-3 h-3" />}
                  <span>Voice</span>
                </button>
                <button
                  onClick={() => setMuted((m) => !m)}
                  disabled={!voiceEnabled}
                  className={`px-2 py-1 rounded-lg text-xs font-medium border transition flex items-center space-x-1 ${
                    muted
                      ? 'bg-rose-900 border-rose-700 text-rose-200'
                      : 'bg-slate-800 border-slate-700 text-slate-400'
                  } disabled:opacity-40`}
                  title="Mute/unmute"
                >
                  {muted ? <VolumeX className="w-3 h-3" /> : <Volume2 className="w-3 h-3" />}
                  <span>{muted ? 'Muted' : 'Mute'}</span>
                </button>
                <input
                  type="range"
                  min={0} max={1} step={0.05}
                  value={volume}
                  onChange={(e) => setVolume(Number(e.target.value))}
                  disabled={!voiceEnabled || muted}
                  className="w-16 accent-brand-500 disabled:opacity-30"
                  title={`Volume: ${Math.round(volume * 100)}%`}
                />
              </div>
            </div>

            <div className="flex items-center space-x-2">
              {/* Snapshot Frame */}
              <button
                onClick={processFrame}
                disabled={!streamActive}
                className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-slate-200 rounded-lg text-xs font-medium border border-slate-700 transition"
              >
                Snapshot Frame
              </button>

              {/* Capture & Compare (2-Branch) */}
              <button
                onClick={captureAndCompare}
                disabled={!streamActive || inspectLoading}
                className="px-3 py-1.5 bg-brand-700 hover:bg-brand-600 disabled:opacity-50 text-white rounded-lg text-xs font-semibold shadow-md shadow-brand-600/20 transition flex items-center space-x-1.5"
              >
                {inspectLoading ? (
                  <>
                    <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                    <span>Analyzing...</span>
                  </>
                ) : (
                  <>
                    <Sparkles className="w-3.5 h-3.5 text-brand-300" />
                    <span>Capture &amp; Compare (2-Branch)</span>
                  </>
                )}
              </button>

              {/* Continuous start/stop */}
              {continuousActive ? (
                <button
                  onClick={stopContinuous}
                  className="px-3.5 py-1.5 bg-rose-600 hover:bg-rose-500 text-white rounded-lg text-xs font-semibold shadow-md shadow-rose-600/20 transition flex items-center space-x-1"
                >
                  <Square className="w-3 h-3 fill-current" />
                  <span>Pause Sampling</span>
                </button>
              ) : (
                <button
                  onClick={startContinuous}
                  disabled={!streamActive}
                  className="px-3.5 py-1.5 bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white rounded-lg text-xs font-semibold shadow-md shadow-emerald-600/20 transition flex items-center space-x-1"
                >
                  <Play className="w-3 h-3 fill-current" />
                  <span>Continuous Run</span>
                </button>
              )}
            </div>
          </div>
        </div>

        {/* ── Right 1 col: Telemetry panel ── */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4 flex flex-col">
          <div className="space-y-4 flex-1">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <h2 className="text-sm font-semibold text-slate-200">Live Recognition Telemetry</h2>
              <span className="text-[10px] font-mono text-slate-400">{lastTimestamp || 'No prediction'}</span>
            </div>

            {/* Error banner */}
            {error && (
              <div className="p-3 bg-rose-950/40 rounded-lg border border-rose-800/60 text-xs text-rose-300 flex items-start space-x-1.5">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{error}</span>
              </div>
            )}

            {/* No sign detected / Non-traffic sign rejection */}
            {latestPrediction && !hasSign && (
              <div className={`p-4 rounded-xl border space-y-3 ${
                latestPrediction.status === 'NOT_A_TRAFFIC_SIGN' || latestPrediction.readability_warning === "It's not a traffic sign."
                  ? 'bg-rose-950/40 border-rose-700/80 text-rose-200'
                  : 'bg-slate-950 border-slate-800'
              }`}>
                <div className={`flex items-center space-x-2 text-xs font-bold font-mono ${
                  latestPrediction.status === 'NOT_A_TRAFFIC_SIGN' || latestPrediction.readability_warning === "It's not a traffic sign."
                    ? 'text-rose-400'
                    : 'text-amber-400'
                }`}>
                  <AlertTriangle className="w-4 h-4 shrink-0" />
                  <span>
                    {latestPrediction.status === 'NOT_A_TRAFFIC_SIGN' || latestPrediction.readability_warning === "It's not a traffic sign."
                      ? "It's not a traffic sign."
                      : "NO TRAFFIC SIGN IN VIEW"}
                  </span>
                </div>
                <p className="text-xs text-slate-300 leading-relaxed">
                  {latestPrediction.status === 'NOT_A_TRAFFIC_SIGN' || latestPrediction.readability_warning === "It's not a traffic sign."
                    ? "The object in camera view is not a valid traffic sign. Recognition and confidence scores are withheld."
                    : (latestPrediction.readability_warning || 'No traffic sign detected. Align sign within center reticle.')}
                </p>
                <div className="text-[11px] text-slate-500 bg-slate-900/60 p-2.5 rounded-lg border border-slate-800">
                  Strict traffic-sign verification active. Non-sign objects (people, vehicles, scenery, furniture) are rejected.
                </div>
              </div>
            )}

            {/* Signs detected list */}
            {hasSign && (
              <div className="space-y-3">
                {/* Readability warning (from primary) */}
                {primaryDet?.readability_warning && (
                  <div className="p-3 bg-amber-950/40 rounded-xl border border-amber-800/60 text-xs text-amber-300 flex items-start space-x-2">
                    <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-amber-400" />
                    <span className="font-medium">{primaryDet.readability_warning}</span>
                  </div>
                )}

                {/* Multiple signs summary banner */}
                {detections.length > 1 && (
                  <div className="px-3 py-2 bg-cyan-950/40 border border-cyan-800/50 rounded-lg text-[11px] font-mono text-cyan-300 flex items-center space-x-2">
                    <Layers className="w-3.5 h-3.5" />
                    <span>{detections.length} signs detected simultaneously</span>
                  </div>
                )}

                {/* Each detection card */}
                {detections.map((det, i) => (
                  <div
                    key={i}
                    className="p-3 rounded-xl bg-slate-950 border space-y-2"
                    style={{ borderColor: boxColor(i) + '50' }}
                  >
                    <div className="flex items-center justify-between">
                      <div className="flex items-center space-x-2">
                        <span
                          className="w-2.5 h-2.5 rounded-full shrink-0"
                          style={{ background: boxColor(i) }}
                        />
                        <span className="text-sm font-bold text-white">{det.class_name}</span>
                      </div>
                      <span
                        className="text-xs font-mono font-bold px-2 py-0.5 rounded-lg border"
                        style={{ color: boxColor(i), borderColor: boxColor(i) + '60', background: boxColor(i) + '15' }}
                      >
                        {(det.confidence * 100).toFixed(1)}%
                      </span>
                    </div>

                    {/* Confidence bar */}
                    <div className="w-full bg-slate-800 rounded-full h-1.5 overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{ width: `${det.confidence * 100}%`, background: boxColor(i) }}
                      />
                    </div>

                    <div className="flex items-center justify-between text-[10px] text-slate-400 font-mono">
                      <span>Class #{det.class_id} · {det.category || 'General'}</span>
                      {latestPrediction?.image_quality && i === 0 && (
                        <span className="text-brand-300">Score: {latestPrediction.image_quality.readability_score}/100</span>
                      )}
                    </div>

                    {/* Cropped ROI thumbnail (primary only) */}
                    {det.cropped_sign_base64 && i === 0 && (
                      <div className="flex items-center space-x-3 pt-1">
                        <img
                          src={`data:image/jpeg;base64,${det.cropped_sign_base64}`}
                          alt="Sign ROI"
                          className="w-12 h-12 object-contain rounded-lg border border-slate-700 bg-slate-900"
                        />
                        <div className="text-[10px] text-slate-400 font-mono space-y-0.5">
                          <div>ROI Patch · {det.detection_method || 'Contour'}</div>
                          {latestPrediction?.frame_skipped && <div className="text-amber-400">Skipped (identical)</div>}
                        </div>
                      </div>
                    )}
                  </div>
                ))}

                {/* Stats for primary sign */}
                {primaryDet && (
                  <div className="grid grid-cols-2 gap-2">
                    <div className="bg-slate-950/70 p-2.5 rounded-lg border border-slate-800">
                      <div className="text-[10px] font-mono uppercase text-slate-500">Entropy</div>
                      <div className="text-sm font-bold text-slate-200 font-mono mt-0.5">
                        {primaryDet.entropy?.toFixed(2) ?? latestPrediction?.prediction?.entropy?.toFixed(2) ?? '—'} bits
                      </div>
                    </div>
                    <div className="bg-slate-950/70 p-2.5 rounded-lg border border-slate-800">
                      <div className="text-[10px] font-mono uppercase text-slate-500">Margin (p1–p2)</div>
                      <div className="text-sm font-bold text-slate-200 font-mono mt-0.5">
                        {primaryDet.margin?.toFixed(2) ?? latestPrediction?.prediction?.margin?.toFixed(2) ?? '—'}
                      </div>
                    </div>
                  </div>
                )}

                {/* Top-5 breakdown for primary sign */}
                {(primaryDet?.top5?.length || latestPrediction?.prediction?.top5?.length) ? (
                  <div className="space-y-2 pt-1 border-t border-slate-800">
                    <div className="text-[10px] font-mono uppercase text-slate-400">Top-5 Candidate Distribution:</div>
                    <div className="space-y-1.5">
                      {(primaryDet?.top5 || latestPrediction?.prediction?.top5 || []).map((c: any, i: number) => (
                        <div key={i} className="flex items-center justify-between text-xs">
                          <span className="text-slate-300 truncate max-w-[130px]">{c.class_name}</span>
                          <div className="flex items-center space-x-2">
                            <div className="w-14 bg-slate-800 h-1.5 rounded-full overflow-hidden">
                              <div
                                className="bg-brand-500 h-full rounded-full"
                                style={{ width: `${c.percentage ?? c.probability * 100}%` }}
                              />
                            </div>
                            <span className="font-mono text-slate-400 w-8 text-right">
                              {(c.percentage ?? c.probability * 100).toFixed(0)}%
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                ) : null}
              </div>
            )}

            {/* Latency / counters */}
            <div className="grid grid-cols-3 gap-2 text-center text-[11px] font-mono">
              <div className="bg-slate-950/60 rounded-lg p-2 border border-slate-800">
                <div className="text-slate-500 text-[9px] uppercase">Latency</div>
                <div className="text-emerald-400 font-bold">{latency} ms</div>
              </div>
              <div className="bg-slate-950/60 rounded-lg p-2 border border-slate-800">
                <div className="text-slate-500 text-[9px] uppercase">Frames</div>
                <div className="text-brand-300 font-bold">{processedCount}</div>
              </div>
              <div className="bg-slate-950/60 rounded-lg p-2 border border-slate-800">
                <div className="text-slate-500 text-[9px] uppercase">Skipped</div>
                <div className="text-amber-400 font-bold">{skippedCount}</div>
              </div>
            </div>

            {/* Last announcement */}
            {lastAnnouncementLabel && (
              <div className="p-2.5 bg-slate-950/60 rounded-lg border border-slate-800 text-[11px] font-mono text-slate-400 flex items-start space-x-1.5">
                <Volume2 className="w-3.5 h-3.5 text-brand-400 shrink-0 mt-0.5" />
                <div>
                  <div className="text-[9px] uppercase text-slate-500 mb-0.5">Last Announcement</div>
                  <div className="text-slate-200">{lastAnnouncementLabel}</div>
                </div>
              </div>
            )}

            {!latestPrediction && (
              <div className="text-center p-8 text-xs text-slate-500 font-mono">
                Awaiting frame capture... Start camera and begin continuous sampling.
              </div>
            )}
          </div>

          <div className="p-3 bg-slate-950/60 rounded-lg border border-slate-800 text-[11px] text-slate-400">
            <strong>Intelligent ROI Localization:</strong> Signs detected via color contours and center priors. Clutter is ignored.
          </div>
        </div>
      </div>

      {/* ── Bottom: Two-Branch Comparison ── */}
      {inspectComparison && (
        <div className="p-6 bg-slate-900 border-2 border-brand-500/50 rounded-2xl shadow-2xl space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <div className="flex items-center space-x-2">
              <Sparkles className="w-5 h-5 text-brand-400" />
              <h2 className="text-base font-bold text-white tracking-tight">
                Camera Snapshot: Two-Branch Inspection &amp; Enhancement Analysis
              </h2>
            </div>
            <button
              onClick={() => setInspectComparison(null)}
              className="p-1.5 text-slate-400 hover:text-white rounded-lg bg-slate-800 hover:bg-slate-700 transition"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <FourViewComparison
            originalImageBase64={inspectComparison.original_image_base64}
            enhancedImageBase64={inspectComparison.enhanced_image_base64}
            enhancedApplied={inspectComparison.enhanced_applied}
            pipelineSteps={inspectComparison.enhancement_pipeline_steps}
            imageQuality={inspectComparison.image_quality}
            enhancedQuality={inspectComparison.enhanced_image_quality}
            originalPrediction={inspectComparison.original_prediction}
            enhancedPrediction={inspectComparison.enhanced_prediction}
            predictionComparison={inspectComparison.prediction_comparison}
            readabilityWarning={inspectComparison.readability_warning}
          />
        </div>
      )}
    </div>
  );
};
