import React, { useState, useEffect } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { 
  ShieldCheck, Activity, Cpu, LogOut, User, RefreshCw, AlertCircle, Smartphone
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { api, getApiBaseUrl } from '../api/client';

export const Navbar: React.FC = () => {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [backendStatus, setBackendStatus] = useState<{
    online: boolean;
    latency: number;
    modelVersion: string;
  }>({
    online: false,
    latency: 0,
    modelVersion: 'v1.0.0-baseline'
  });
  const [testing, setTesting] = useState(false);

  const checkStatus = async () => {
    try {
      const start = performance.now();
      const health = await api.getHealth();
      const lat = Math.round(performance.now() - start);
      setBackendStatus({
        online: health.status === 'healthy',
        latency: lat,
        modelVersion: health.active_model_version || 'v1.0.0-baseline'
      });
    } catch {
      setBackendStatus({
        online: false,
        latency: 0,
        modelVersion: 'Disconnected'
      });
    }
  };

  useEffect(() => {
    checkStatus();
    const interval = setInterval(checkStatus, 15000);
    return () => clearInterval(interval);
  }, []);

  const handleTestAll = async () => {
    setTesting(true);
    try {
      await api.testConnections();
      await checkStatus();
      navigate('/settings');
    } catch (err) {
      console.error(err);
    } finally {
      setTesting(false);
    }
  };

  return (
    <header className="h-16 bg-slate-900 border-b border-slate-800 px-6 flex items-center justify-between sticky top-0 z-40">
      <div className="flex items-center space-x-3">
        <Link to="/" className="flex items-center space-x-3 group">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-brand-600 to-blue-400 flex items-center justify-center shadow-lg shadow-brand-500/20 group-hover:scale-105 transition-transform">
            <ShieldCheck className="w-6 h-6 text-white" />
          </div>
          <div>
            <div className="text-base font-bold text-white tracking-tight flex items-center space-x-2">
              <span>Traffic Sign Monitor</span>
              <span className="text-[10px] uppercase font-mono px-1.5 py-0.5 rounded bg-brand-900/60 text-brand-300 border border-brand-700/50">
                Drift Adaptation
              </span>
            </div>
            <p className="text-xs text-slate-400 hidden sm:block">
              Deep Learning Model Degradation Detection & Robust Adaptation
            </p>
          </div>
        </Link>
      </div>

      <div className="flex items-center space-x-4">
        {/* Backend & Model Status Badges */}
        <div className="hidden md:flex items-center space-x-2 bg-slate-950/60 border border-slate-800 rounded-lg px-3 py-1.5 text-xs font-mono">
          <span className="flex items-center space-x-1.5">
            <span className={`w-2 h-2 rounded-full ${backendStatus.online ? 'bg-emerald-500 animate-pulse' : 'bg-rose-500'}`} />
            <span className={backendStatus.online ? 'text-slate-300' : 'text-rose-400'}>
              {backendStatus.online ? `API ${backendStatus.latency}ms` : 'API Offline'}
            </span>
          </span>
          <span className="text-slate-600">|</span>
          <span className="flex items-center space-x-1 text-slate-300">
            <Cpu className="w-3.5 h-3.5 text-brand-400" />
            <span className="text-brand-300">{backendStatus.modelVersion}</span>
          </span>
        </div>

        {/* Android APK Download Button */}
        <a
          href={`${getApiBaseUrl()}/uploads/traffic-sign-monitor.apk`}
          download="traffic-sign-monitor.apk"
          className="flex items-center space-x-1.5 px-3 py-1.5 bg-emerald-600 hover:bg-emerald-500 active:bg-emerald-700 text-white rounded-lg text-xs font-semibold shadow-md shadow-emerald-600/20 transition"
          title="Download Android APK (Direct Install for Phone)"
        >
          <Smartphone className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">Download APK</span>
        </a>

        {/* Test All Connections CTA */}
        <button
          onClick={handleTestAll}
          disabled={testing}
          className="flex items-center space-x-1.5 px-3 py-1.5 bg-slate-800 hover:bg-slate-700 active:bg-slate-600 text-slate-200 rounded-lg text-xs font-medium border border-slate-700 transition"
          title="Run real live connection verification across Backend, Database, Model, Weather API"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${testing ? 'animate-spin text-brand-400' : 'text-slate-400'}`} />
          <span className="hidden sm:inline">Test Connections</span>
        </button>

        {/* User Profile */}
        {user ? (
          <div className="flex items-center space-x-3 pl-2 border-l border-slate-800">
            <div className="text-right hidden sm:block">
              <div className="text-xs font-semibold text-slate-200">{user.username}</div>
              <div className="text-[10px] uppercase text-brand-400 font-mono tracking-wider">{user.role}</div>
            </div>
            <button
              onClick={logout}
              className="p-2 rounded-lg bg-slate-800/80 hover:bg-rose-950/50 hover:text-rose-400 text-slate-400 transition"
              title="Logout"
            >
              <LogOut className="w-4 h-4" />
            </button>
          </div>
        ) : (
          <Link
            to="/settings"
            className="flex items-center space-x-1.5 px-3 py-1.5 bg-brand-600 hover:bg-brand-500 text-white rounded-lg text-xs font-medium transition shadow-md shadow-brand-600/20"
          >
            <User className="w-3.5 h-3.5" />
            <span>Sign In</span>
          </Link>
        )}
      </div>
    </header>
  );
};
