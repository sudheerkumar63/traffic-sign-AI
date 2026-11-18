import React, { useState, useEffect } from 'react';
import { 
  GitPullRequest, Play, RefreshCw, CheckCircle2, AlertTriangle, 
  Cpu, ArrowRight, ShieldAlert, LineChart
} from 'lucide-react';
import { api } from '../api/client';

export const AdaptationPage: React.FC = () => {
  const [jobs, setJobs] = useState<any[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [training, setTraining] = useState<boolean>(false);
  const [trainStatus, setTrainStatus] = useState<any>(null);
  const [candidateTag, setCandidateTag] = useState<string>('v1.1.0-adapted');
  const [epochs, setEpochs] = useState<number>(3);
  const [learningRate, setLearningRate] = useState<number>(0.0003);

  const loadJobs = async () => {
    try {
      const res = await api.getAdaptationJobs();
      setJobs(res || []);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadJobs();
  }, []);

  const handleTriggerAdaptation = async (e: React.FormEvent) => {
    e.preventDefault();
    setTraining(true);
    setTrainStatus(null);
    try {
      const res = await api.triggerAdaptation({
        candidate_tag: candidateTag,
        epochs,
        learning_rate: learningRate,
        suites: ['val_rain', 'val_fog', 'val_glare', 'val_blur', 'val_lowlight']
      });
      setTrainStatus(res);
      await loadJobs();
    } catch (err: any) {
      setTrainStatus({ status: 'ERROR', message: err.message || 'Fine-tuning failed' });
    } finally {
      setTraining(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Selective Model Adaptation</h1>
          <p className="text-xs text-slate-400 mt-1">
            Adapts CNN representation under environmental drift. Freezes early edge/texture filters and tunes semantic layers with L2 regularization.
          </p>
        </div>

        <button
          onClick={loadJobs}
          className="flex items-center space-x-1.5 px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-300 rounded-lg text-xs font-medium border border-slate-700 transition"
        >
          <RefreshCw className="w-3.5 h-3.5 text-slate-400" />
          <span>Refresh Jobs</span>
        </button>
      </div>

      {/* Trigger Form & Architecture Notice */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Form */}
        <div className="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <h2 className="text-sm font-semibold text-slate-200">Configure Domain Adaptation Job</h2>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-brand-950 text-brand-300 border border-brand-800">
              PyTorch AdamW
            </span>
          </div>

          <form onSubmit={handleTriggerAdaptation} className="space-y-4 text-xs">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <div className="space-y-1">
                <label className="text-slate-300 font-medium">Candidate Version Tag</label>
                <input
                  type="text"
                  value={candidateTag}
                  onChange={(e) => setCandidateTag(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-700 text-slate-200 rounded-lg p-2 font-mono"
                  required
                />
              </div>

              <div className="space-y-1">
                <label className="text-slate-300 font-medium">Epochs (1 - 10)</label>
                <input
                  type="number" min="1" max="10"
                  value={epochs}
                  onChange={(e) => setEpochs(Number(e.target.value))}
                  className="w-full bg-slate-950 border border-slate-700 text-slate-200 rounded-lg p-2 font-mono"
                />
              </div>

              <div className="space-y-1">
                <label className="text-slate-300 font-medium">Learning Rate (Warmup)</label>
                <input
                  type="number" step="0.0001" min="0.00001" max="0.01"
                  value={learningRate}
                  onChange={(e) => setLearningRate(Number(e.target.value))}
                  className="w-full bg-slate-950 border border-slate-700 text-slate-200 rounded-lg p-2 font-mono"
                />
              </div>
            </div>

            <div className="p-3 bg-slate-950/60 rounded-lg border border-slate-800 text-[11px] text-slate-400 space-y-1">
              <div className="font-semibold text-slate-300">Target Environmental Suites:</div>
              <div className="flex flex-wrap gap-2 pt-1 font-mono text-[10px]">
                <span className="px-2 py-0.5 rounded bg-slate-800 text-brand-300">val_rain (heavy precipitation)</span>
                <span className="px-2 py-0.5 rounded bg-slate-800 text-brand-300">val_fog (dense haze)</span>
                <span className="px-2 py-0.5 rounded bg-slate-800 text-brand-300">val_glare (headlight bloom)</span>
                <span className="px-2 py-0.5 rounded bg-slate-800 text-brand-300">val_blur (directional PSF)</span>
                <span className="px-2 py-0.5 rounded bg-slate-800 text-brand-300">val_lowlight (night/noise)</span>
              </div>
            </div>

            <button
              type="submit"
              disabled={training}
              className="w-full py-2.5 px-4 bg-brand-600 hover:bg-brand-500 disabled:opacity-50 text-white rounded-xl text-xs font-semibold shadow-md shadow-brand-600/20 transition flex items-center justify-center space-x-2"
            >
              {training ? (
                <>
                  <RefreshCw className="w-4 h-4 animate-spin" />
                  <span>Fine-Tuning Semantic CNN Layers on Drift Data...</span>
                </>
              ) : (
                <>
                  <Play className="w-4 h-4 fill-current" />
                  <span>Launch Selective Fine-Tuning Job</span>
                </>
              )}
            </button>
          </form>

          {trainStatus && (
            <div className={`p-4 rounded-xl border text-xs space-y-2 ${
              trainStatus.status === 'ADAPTATION_COMPLETED'
                ? 'bg-emerald-950/40 border-emerald-800/80 text-emerald-200'
                : 'bg-rose-950/40 border-rose-800/80 text-rose-200'
            }`}>
              <div className="font-bold flex items-center space-x-2">
                <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                <span>{trainStatus.status}</span>
              </div>
              {trainStatus.result?.epoch_logs && (
                <div className="space-y-1 font-mono text-[11px] pt-1 border-t border-emerald-900/60">
                  {trainStatus.result.epoch_logs.map((ep: any) => (
                    <div key={ep.epoch} className="flex justify-between">
                      <span>Epoch {ep.epoch}/{epochs}:</span>
                      <span>Loss: {ep.loss} | Train Acc: {ep.accuracy}%</span>
                    </div>
                  ))}
                </div>
              )}
              <div className="text-[11px] pt-1">
                Candidate model checkpoint saved as <strong className="font-mono">{candidateTag}.pt</strong>. Staged for Safety Verification.
              </div>
            </div>
          )}
        </div>

        {/* Safety Gate Warning (Requirement 8 & 9) */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
          <div className="flex items-center space-x-2 border-b border-slate-800 pb-3">
            <ShieldAlert className="w-4 h-4 text-amber-400" />
            <h2 className="text-sm font-semibold text-slate-200">Strict Human Approval Gate</h2>
          </div>

          <div className="text-xs text-slate-300 leading-relaxed space-y-3">
            <p>
              <strong>Do not automatically deploy:</strong> Adapted models are never deployed automatically without explicit human authorization.
            </p>
            <div className="p-3 bg-amber-950/30 rounded-lg border border-amber-900/50 text-amber-200/90 text-[11px] space-y-1">
              <div className="font-bold">Required Safety Verification:</div>
              <ul className="list-disc list-inside space-y-0.5 text-amber-300/80">
                <li>Clear-weather accuracy regression &lt; 3.5%</li>
                <li>Adverse weather robustness &gt; 50%</li>
                <li>Macro F1-score integrity across 43 classes</li>
              </ul>
            </div>
            <p className="text-[11px] text-slate-400">
              Navigate to <strong>Safety Verification</strong> to run regression audits, approve, or reject candidate checkpoints.
            </p>
          </div>
        </div>
      </div>

      {/* Adaptation History Table */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <h2 className="text-sm font-semibold text-slate-200">Adaptation Jobs History</h2>
          <span className="text-[11px] font-mono text-slate-400">Total: {jobs.length}</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-950 text-slate-400 font-mono uppercase text-[10px]">
              <tr>
                <th className="p-3 rounded-l-lg">Job Tag</th>
                <th className="p-3">Triggered</th>
                <th className="p-3">Baseline</th>
                <th className="p-3">Epochs</th>
                <th className="p-3">Loss</th>
                <th className="p-3">Clear Acc</th>
                <th className="p-3">Regression</th>
                <th className="p-3">Status</th>
                <th className="p-3 rounded-r-lg">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-sans">
              {jobs.length > 0 ? (
                jobs.map((j) => (
                  <tr key={j.id} className="hover:bg-slate-800/40 transition">
                    <td className="p-3 font-mono font-bold text-white">{j.job_tag}</td>
                    <td className="p-3 font-mono text-slate-400 text-[11px]">
                      {new Date(j.triggered_at).toLocaleString()}
                    </td>
                    <td className="p-3 font-mono text-slate-300">{j.baseline_version}</td>
                    <td className="p-3 font-mono text-slate-300">{j.epochs}</td>
                    <td className="p-3 font-mono text-brand-300">{j.final_loss?.toFixed(4) || '—'}</td>
                    <td className="p-3 font-mono text-emerald-400">{(j.candidate_clear_acc * 100).toFixed(1)}%</td>
                    <td className="p-3 font-mono text-slate-300">{(j.regression_pct * 100).toFixed(1)}%</td>
                    <td className="p-3">
                      <span className={`px-2 py-0.5 rounded text-[10px] font-mono font-bold ${
                        j.status === 'completed' ? 'bg-emerald-950 text-emerald-400 border border-emerald-800' : 'bg-amber-950 text-amber-400'
                      }`}>
                        {j.status}
                      </span>
                    </td>
                    <td className="p-3">
                      <a
                        href="/safety"
                        className="px-2.5 py-1 bg-brand-900/60 hover:bg-brand-800 text-brand-200 rounded text-[11px] font-medium border border-brand-700/60 transition inline-block"
                      >
                        Safety Audit
                      </a>
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={9} className="p-6 text-center text-slate-500 font-mono">
                    No adaptation jobs recorded. Launch selective fine-tuning above.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
