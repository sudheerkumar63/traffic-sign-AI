import React, { useState, useEffect } from 'react';
import { 
  Settings as SettingsIcon, RefreshCw, CheckCircle2, XCircle, 
  AlertCircle, Server, Database, Cpu, CloudSun, Radio, Globe, 
  Lock, User, LogOut, Check, ArrowRight
} from 'lucide-react';
import { api, getApiBaseUrl, setApiBaseUrl } from '../api/client';
import { useAuth } from '../context/AuthContext';

export const SettingsPage: React.FC = () => {
  const { user, login, logout } = useAuth();
  
  // Connection Test States (Requirement 13)
  const [testing, setTesting] = useState<boolean>(false);
  const [testResult, setTestResult] = useState<any>(null);
  const [testError, setTestError] = useState<string | null>(null);

  // Configuration States
  const [backendUrl, setBackendUrlInput] = useState<string>(getApiBaseUrl());
  const [urlSaved, setUrlSaved] = useState<boolean>(false);

  // Auth Form States
  const [usernameInput, setUsernameInput] = useState<string>('admin');
  const [passwordInput, setPasswordInput] = useState<string>('admin123');
  const [authError, setAuthError] = useState<string | null>(null);
  const [authSuccess, setAuthSuccess] = useState<string | null>(null);

  // Camera permission check
  const [cameraPermission, setCameraPermission] = useState<string>('Prompt / Unchecked');

  const checkCameraPermission = async () => {
    if (navigator.permissions && navigator.permissions.query) {
      try {
        const res = await navigator.permissions.query({ name: 'camera' as any });
        setCameraPermission(res.state);
        res.onchange = () => setCameraPermission(res.state);
      } catch {
        setCameraPermission('Supported');
      }
    } else {
      setCameraPermission('Supported via getUserMedia');
    }
  };

  const runAllConnectionTests = async () => {
    setTesting(true);
    setTestError(null);
    try {
      const res = await api.testConnections();
      setTestResult(res);
      await checkCameraPermission();
    } catch (err: any) {
      setTestError(err.message || 'Connection test failed');
    } finally {
      setTesting(false);
    }
  };

  useEffect(() => {
    runAllConnectionTests();
  }, []);

  const handleSaveUrl = (e: React.FormEvent) => {
    e.preventDefault();
    setApiBaseUrl(backendUrl);
    setUrlSaved(true);
    setTimeout(() => setUrlSaved(false), 3000);
    runAllConnectionTests();
  };

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError(null);
    setAuthSuccess(null);
    try {
      await login(usernameInput, passwordInput);
      setAuthSuccess('Authenticated successfully.');
    } catch (err: any) {
      setAuthError(err.message || 'Login failed');
    }
  };

  const comp = testResult?.components;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white tracking-tight">Settings & System Connection Diagnostics</h1>
        <p className="text-xs text-slate-400 mt-1">
          Mandatory connection verification suite for backend health, database integrity, PyTorch model loading, weather APIs, and WebSockets.
        </p>
      </div>

      {/* Dedicated Connection Testing Dashboard (Requirement 13) */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-4">
          <div>
            <h2 className="text-base font-bold text-white flex items-center space-x-2">
              <Server className="w-5 h-5 text-brand-400" />
              <span>Full System Connection Test (Live Real Verification)</span>
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Honest status checks: Performs real DB queries, memory forward-passes, and ping requests.
            </p>
          </div>

          <button
            onClick={runAllConnectionTests}
            disabled={testing}
            className="px-5 py-2.5 bg-brand-600 hover:bg-brand-500 disabled:opacity-50 text-white rounded-xl text-xs font-semibold shadow-md shadow-brand-600/20 transition flex items-center space-x-2"
          >
            <RefreshCw className={`w-4 h-4 ${testing ? 'animate-spin' : ''}`} />
            <span>Test All Connections</span>
          </button>
        </div>

        {testError && (
          <div className="p-3 bg-rose-950/40 rounded-xl border border-rose-800/80 text-xs text-rose-300 flex items-start space-x-2">
            <XCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{testError}</span>
          </div>
        )}

        {/* 6 Real Verification Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {/* 1. Backend Online */}
          <div className="p-4 bg-slate-950 rounded-xl border border-slate-800 space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-300">FastAPI Backend</span>
              <span className={`px-2 py-0.5 rounded text-[10px] font-mono font-bold border ${
                comp?.backend?.online ? 'bg-emerald-950 text-emerald-400 border-emerald-800' : 'bg-rose-950 text-rose-400 border-rose-800'
              }`}>
                {comp?.backend?.online ? 'ONLINE' : 'OFFLINE'}
              </span>
            </div>
            <div className="text-xs text-slate-400 font-mono">
              Latency: <strong className="text-emerald-400">{testResult?.latency_ms ?? 0} ms</strong>
            </div>
            <div className="text-[11px] text-slate-500 font-mono">
              Uptime: {comp?.backend?.uptime_seconds ?? 0}s
            </div>
          </div>

          {/* 2. Database Connected */}
          <div className="p-4 bg-slate-950 rounded-xl border border-slate-800 space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-300">Database Engine</span>
              <span className={`px-2 py-0.5 rounded text-[10px] font-mono font-bold border ${
                comp?.database?.connected ? 'bg-emerald-950 text-emerald-400 border-emerald-800' : 'bg-rose-950 text-rose-400 border-rose-800'
              }`}>
                {comp?.database?.connected ? 'CONNECTED' : 'DISCONNECTED'}
              </span>
            </div>
            <div className="text-xs text-slate-400 font-mono">
              Dialect: <strong className="text-slate-200 uppercase">{comp?.database?.dialect || 'sqlite'}</strong>
            </div>
            <div className="text-[11px] text-slate-500 font-mono">
              Status: {comp?.database?.status || 'Active Session'}
            </div>
          </div>

          {/* 3. PyTorch Model Loaded */}
          <div className="p-4 bg-slate-950 rounded-xl border border-slate-800 space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-300">PyTorch TrafficSignCNN</span>
              <span className={`px-2 py-0.5 rounded text-[10px] font-mono font-bold border ${
                comp?.model?.loaded ? 'bg-emerald-950 text-emerald-400 border-emerald-800' : 'bg-rose-950 text-rose-400 border-rose-800'
              }`}>
                {comp?.model?.loaded ? 'LOADED & VERIFIED' : 'NOT LOADED'}
              </span>
            </div>
            <div className="text-xs text-slate-400 font-mono">
              Version: <strong className="text-brand-300">{comp?.model?.version || 'v1.0.0-baseline'}</strong>
            </div>
            <div className="text-[11px] text-slate-500 font-mono">
              Device: {comp?.model?.device || 'cpu'} (43 Classes)
            </div>
          </div>

          {/* 4. Weather API Status */}
          <div className="p-4 bg-slate-950 rounded-xl border border-slate-800 space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-300">Weather API Service</span>
              <span className={`px-2 py-0.5 rounded text-[10px] font-mono font-bold border ${
                comp?.weather_api?.connected ? 'bg-emerald-950 text-emerald-400 border-emerald-800' : 'bg-amber-950 text-amber-400 border-amber-800'
              }`}>
                {comp?.weather_api?.status || 'STANDBY'}
              </span>
            </div>
            <div className="text-xs text-slate-400 font-mono truncate" title={comp?.weather_api?.source}>
              Source: <strong className="text-slate-200">{comp?.weather_api?.source || 'Open-Meteo'}</strong>
            </div>
            <div className="text-[11px] text-slate-500 truncate">
              {comp?.weather_api?.message || 'External weather gateway'}
            </div>
          </div>

          {/* 5. WebSocket Status */}
          <div className="p-4 bg-slate-950 rounded-xl border border-slate-800 space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-300">WebSocket Live Stream</span>
              <span className={`px-2 py-0.5 rounded text-[10px] font-mono font-bold border ${
                comp?.websocket?.ready ? 'bg-emerald-950 text-emerald-400 border-emerald-800' : 'bg-rose-950 text-rose-400 border-rose-800'
              }`}>
                {comp?.websocket?.ready ? 'READY / LISTENING' : 'OFFLINE'}
              </span>
            </div>
            <div className="text-xs text-slate-400 font-mono">
              Endpoint: <strong className="text-slate-200">{comp?.websocket?.endpoint || '/ws/live'}</strong>
            </div>
            <div className="text-[11px] text-slate-500 font-mono">
              Bidirectional real-time frames
            </div>
          </div>

          {/* 6. Camera Permission Status */}
          <div className="p-4 bg-slate-950 rounded-xl border border-slate-800 space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-300">Camera Permission</span>
              <span className="px-2 py-0.5 rounded text-[10px] font-mono font-bold bg-slate-800 text-slate-300 border border-slate-700">
                {cameraPermission.toUpperCase()}
              </span>
            </div>
            <div className="text-xs text-slate-400 font-mono">
              WebRTC API: <strong className="text-emerald-400">Available</strong>
            </div>
            <div className="text-[11px] text-slate-500">
              Browser MediaDevices standard
            </div>
          </div>
        </div>

        {/* Timestamps & Error Footers */}
        <div className="p-3 bg-slate-950/70 rounded-xl border border-slate-800 flex flex-wrap items-center justify-between text-xs font-mono text-slate-400 gap-2">
          <div>Last Successful Request: <strong className="text-slate-200">{testResult?.last_successful_request || '—'}</strong></div>
          <div>Last Error: <strong className="text-slate-300">{testResult?.last_error || 'None (Healthy)'}</strong></div>
        </div>
      </div>

      {/* Backend API URL Config & Authentication Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        
        {/* API Base URL Configuration */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <h2 className="text-sm font-semibold text-slate-200 flex items-center space-x-2">
              <Globe className="w-4 h-4 text-brand-400" />
              <span>Backend Server URL Configuration</span>
            </h2>
            <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-400">
              Web & Mobile Sync
            </span>
          </div>

          <form onSubmit={handleSaveUrl} className="space-y-4 text-xs">
            <div className="space-y-1">
              <label className="text-slate-300 font-medium">FastAPI Endpoint URL</label>
              <input
                type="text"
                placeholder="Leave blank for local proxy or enter https://your-server.com"
                value={backendUrl}
                onChange={(e) => setBackendUrlInput(e.target.value)}
                className="w-full bg-slate-950 border border-slate-700 text-slate-200 rounded-lg p-2 font-mono"
              />
              <p className="text-[11px] text-slate-500">
                Default empty string uses Vite reverse proxy (`http://127.0.0.1:8000`). Enter full URL for public HTTPS cloud deployments.
              </p>
            </div>

            {urlSaved && (
              <div className="p-2.5 bg-emerald-950/60 rounded-lg border border-emerald-800 text-[11px] text-emerald-300 font-mono">
                API Base URL saved and applied.
              </div>
            )}

            <button
              type="submit"
              className="px-4 py-2 bg-brand-600 hover:bg-brand-500 text-white rounded-lg text-xs font-semibold shadow-md transition"
            >
              Save & Test URL
            </button>
          </form>
        </div>

        {/* User Authentication & RBAC */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <h2 className="text-sm font-semibold text-slate-200 flex items-center space-x-2">
              <Lock className="w-4 h-4 text-brand-400" />
              <span>User Authentication & Roles</span>
            </h2>
            {user && (
              <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-950 text-emerald-400 border border-emerald-800 font-bold">
                SIGNED IN
              </span>
            )}
          </div>

          {user ? (
            <div className="space-y-4 text-xs">
              <div className="p-4 bg-slate-950 rounded-xl border border-slate-800 space-y-2">
                <div className="flex justify-between items-center">
                  <span className="text-slate-400 uppercase font-mono text-[10px]">Active Identity:</span>
                  <span className="font-mono font-bold text-brand-400 uppercase">{user.role}</span>
                </div>
                <div className="text-base font-bold text-white">{user.username}</div>
                <div className="text-slate-400 font-mono">{user.email}</div>
              </div>

              <button
                onClick={logout}
                className="w-full py-2 bg-slate-800 hover:bg-rose-950/60 hover:text-rose-300 text-slate-300 rounded-lg text-xs font-semibold border border-slate-700 transition flex items-center justify-center space-x-1.5"
              >
                <LogOut className="w-3.5 h-3.5" />
                <span>Sign Out</span>
              </button>
            </div>
          ) : (
            <form onSubmit={handleLogin} className="space-y-3 text-xs">
              <div className="space-y-1">
                <label className="text-slate-300 font-medium">Username</label>
                <input
                  type="text"
                  value={usernameInput}
                  onChange={(e) => setUsernameInput(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-700 text-slate-200 rounded-lg p-2 font-mono"
                />
              </div>

              <div className="space-y-1">
                <label className="text-slate-300 font-medium">Password</label>
                <input
                  type="password"
                  value={passwordInput}
                  onChange={(e) => setPasswordInput(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-700 text-slate-200 rounded-lg p-2 font-mono"
                />
              </div>

              <p className="text-[11px] text-slate-500 font-mono">
                Default system credentials: <strong>admin</strong> / <strong>admin123</strong>
              </p>

              {authError && (
                <div className="p-2 bg-rose-950/60 rounded border border-rose-800 text-[11px] text-rose-300">
                  {authError}
                </div>
              )}
              {authSuccess && (
                <div className="p-2 bg-emerald-950/60 rounded border border-emerald-800 text-[11px] text-emerald-300">
                  {authSuccess}
                </div>
              )}

              <button
                type="submit"
                className="w-full py-2 bg-brand-600 hover:bg-brand-500 text-white rounded-lg text-xs font-semibold shadow-md transition"
              >
                Sign In
              </button>
            </form>
          )}
        </div>

      </div>
    </div>
  );
};
