import React, { useState, useEffect } from 'react';
import { 
  ShieldAlert, ShieldCheck, RefreshCw, AlertTriangle, CheckCircle2, 
  RotateCcw, Check, X, ArrowRight, Activity, Cpu
} from 'lucide-react';
import { api } from '../api/client';

export const SafetyPage: React.FC = () => {
  const [models, setModels] = useState<any[]>([]);
  const [selectedVersion, setSelectedVersion] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(true);
  const [verifying, setVerifying] = useState<boolean>(false);
  const [auditResult, setAuditResult] = useState<any>(null);
  const [actionMsg, setActionMsg] = useState<string | null>(null);

  const loadData = async () => {
    try {
      const modelList = await api.getModels();
      setModels(modelList || []);
      if (modelList && modelList.length > 0 && !selectedVersion) {
        setSelectedVersion(modelList[0].version_tag);
      }
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const handleRunVerification = async () => {
    setVerifying(true);
    setActionMsg(null);
    try {
      const res = await api.verifySafety(selectedVersion);
      setAuditResult(res);
    } catch (err: any) {
      setActionMsg(`Verification error: ${err.message || 'Audit failed'}`);
    } finally {
      setVerifying(false);
    }
  };

  const handleApprove = async () => {
    if (!selectedVersion) return;
    try {
      const res = await api.approveModel(selectedVersion);
      setActionMsg(`Approved and deployed: ${res.message}`);
      await loadData();
    } catch (err: any) {
      setActionMsg(`Approval failed: ${err.message}`);
    }
  };

  const handleRollback = async () => {
    try {
      const res = await api.rollbackModel();
      setActionMsg(`Rollback executed: ${res.message}`);
      await loadData();
    } catch (err: any) {
      setActionMsg(`Rollback failed: ${err.message}`);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Pre-Deployment Safety Verification</h1>
          <p className="text-xs text-slate-400 mt-1">
            Rigorous multi-condition validation across Clear, Rain, Fog, Glare, Blur, and Low-Light suites. Enforces clear-weather regression checks.
          </p>
        </div>

        <div className="flex items-center space-x-3">
          <button
            onClick={handleRollback}
            className="flex items-center space-x-1.5 px-3 py-1.5 bg-rose-950/60 hover:bg-rose-900 text-rose-300 rounded-lg text-xs font-medium border border-rose-800 transition"
            title="Rollback active model to pristine baseline"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>Rollback to Baseline</span>
          </button>
        </div>
      </div>

      {/* Audit Target Selector Strip */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center space-x-3">
          <span className="text-xs text-slate-300 font-medium">Select Model to Audit:</span>
          <select
            value={selectedVersion}
            onChange={(e) => { setSelectedVersion(e.target.value); setAuditResult(null); }}
            className="bg-slate-950 border border-slate-700 text-slate-200 rounded-lg px-3 py-1.5 text-xs font-mono"
          >
            {models.map((m) => (
              <option key={m.id} value={m.version_tag}>
                {m.version_tag} ({m.status.toUpperCase()}) {m.is_active ? '• [ACTIVE]' : ''}
              </option>
            ))}
          </select>
        </div>

        <button
          onClick={handleRunVerification}
          disabled={verifying || !selectedVersion}
          className="px-5 py-2 bg-brand-600 hover:bg-brand-500 disabled:opacity-50 text-white rounded-xl text-xs font-semibold shadow-md shadow-brand-600/20 transition flex items-center space-x-2"
        >
          {verifying ? (
            <>
              <RefreshCw className="w-4 h-4 animate-spin" />
              <span>Running 6-Suite Multi-Environmental Audit...</span>
            </>
          ) : (
            <>
              <ShieldCheck className="w-4 h-4" />
              <span>Run Multi-Condition Verification</span>
            </>
          )}
        </button>
      </div>

      {actionMsg && (
        <div className="p-3 bg-brand-950/60 rounded-xl border border-brand-800 text-xs text-brand-300 font-mono">
          {actionMsg}
        </div>
      )}

      {/* Audit Results Container */}
      {auditResult && (
        <div className="space-y-6 pt-2">
          {/* Decision Card */}
          <div className={`p-5 rounded-xl border flex flex-col sm:flex-row sm:items-center justify-between gap-4 shadow-lg ${
            auditResult.overall_passed
              ? 'bg-emerald-950/30 border-emerald-800/80 text-emerald-200'
              : 'bg-rose-950/40 border-rose-800/80 text-rose-200'
          }`}>
            <div className="flex items-center space-x-3">
              <div className={`w-10 h-10 rounded-xl flex items-center justify-center ${
                auditResult.overall_passed ? 'bg-emerald-900/60 text-emerald-300' : 'bg-rose-900/60 text-rose-300'
              }`}>
                {auditResult.overall_passed ? <CheckCircle2 className="w-6 h-6" /> : <AlertTriangle className="w-6 h-6" />}
              </div>
              <div>
                <div className="text-base font-bold">
                  {auditResult.overall_passed ? 'Safety Gate Status: PASSED & READY' : 'Safety Gate Status: REJECTED (Criteria Failed)'}
                </div>
                <div className="text-xs opacity-80">
                  Target: {selectedVersion} • Clear Acc: {(auditResult.current_clear_accuracy * 100).toFixed(1)}% • Regression: {(auditResult.clear_regression * 100).toFixed(1)}%
                </div>
              </div>
            </div>

            <div className="flex items-center space-x-3">
              {auditResult.overall_passed ? (
                <button
                  onClick={handleApprove}
                  className="px-4 py-2 bg-emerald-600 hover:bg-emerald-500 text-white rounded-xl text-xs font-semibold shadow-md transition flex items-center space-x-1.5"
                >
                  <Check className="w-4 h-4" />
                  <span>Approve & Deploy to Production</span>
                </button>
              ) : (
                <button
                  disabled
                  className="px-4 py-2 bg-slate-800 text-slate-500 rounded-xl text-xs font-semibold cursor-not-allowed"
                >
                  Deployment Blocked by Safety Gate
                </button>
              )}
            </div>
          </div>

          {/* Acceptance Criteria Checklist */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
            <h2 className="text-sm font-semibold text-slate-200 border-b border-slate-800 pb-3">
              Deployment Acceptance Criteria
            </h2>
            <div className="space-y-3">
              {auditResult.acceptance_criteria.map((item: any, idx: number) => (
                <div key={idx} className="flex items-start justify-between p-3 rounded-lg bg-slate-950/70 border border-slate-800 text-xs">
                  <div className="space-y-0.5">
                    <div className="font-semibold text-white">{item.name}</div>
                    <div className="text-[11px] text-slate-400">Required: {item.required}</div>
                    <div className="text-[11px] text-brand-300 font-mono">Actual: {item.actual}</div>
                  </div>
                  <span className={`px-2.5 py-1 rounded text-xs font-mono font-bold border ${
                    item.status === 'PASS' ? 'bg-emerald-950 text-emerald-400 border-emerald-800' : 'bg-rose-950 text-rose-400 border-rose-800'
                  }`}>
                    {item.status}
                  </span>
                </div>
              ))}
            </div>
          </div>

          {/* Per-Environmental Suite Evaluation Grid */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
            <h2 className="text-sm font-semibold text-slate-200 border-b border-slate-800 pb-3">
              Multi-Environmental Benchmark Suite Performance
            </h2>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
              {Object.entries(auditResult.suite_results).map(([suiteName, data]: [string, any]) => (
                <div key={suiteName} className="p-4 bg-slate-950 rounded-xl border border-slate-800 space-y-2">
                  <div className="flex items-center justify-between text-xs font-mono uppercase">
                    <span className="font-bold text-slate-300">{suiteName} Benchmark</span>
                    <span className="text-brand-400 font-bold">{data.accuracy_pct ?? (data.accuracy * 100).toFixed(1)}% Acc</span>
                  </div>
                  <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden">
                    <div
                      className="bg-brand-500 h-full rounded-full"
                      style={{ width: `${data.accuracy_pct ?? data.accuracy * 100}%` }}
                    />
                  </div>
                  <div className="grid grid-cols-2 text-[11px] font-mono text-slate-400 pt-1 border-t border-slate-800/80">
                    <div>F1-Macro: <strong className="text-slate-200">{data.f1_pct ?? (data.f1_macro * 100).toFixed(1)}%</strong></div>
                    <div>Samples: <strong className="text-slate-200">{data.sample_count}</strong></div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Research Disclaimer */}
          <div className="p-4 bg-slate-900 border border-slate-800 rounded-xl text-xs text-slate-400 leading-relaxed">
            <strong>Safety Verification Notice:</strong> {auditResult.disclaimer}
          </div>
        </div>
      )}
    </div>
  );
};
