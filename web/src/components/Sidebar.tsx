import React from 'react';
import { NavLink } from 'react-router-dom';
import { 
  LayoutDashboard, Eye, Video, Sparkles, Sliders, BarChart3, 
  TrendingDown, AlertTriangle, GitPullRequest, ShieldAlert, LineChart, 
  History, Database, Box, CloudSun, FlaskConical, Settings, CheckCircle2,
  Scale
} from 'lucide-react';

interface NavSection {
  title: string;
  items: {
    name: string;
    path: string;
    icon: React.ComponentType<{ className?: string }>;
    badge?: string;
  }[];
}

const navSections: NavSection[] = [
  {
    title: 'Core Operations',
    items: [
      { name: 'Dashboard', path: '/', icon: LayoutDashboard },
      { name: 'Traffic Sign Recognition', path: '/recognition', icon: Eye },
      { name: 'Live Camera Recognition', path: '/camera', icon: Video, badge: 'Live' },
      { name: 'Image Enhancement', path: '/enhancement', icon: Sparkles },
      { name: 'Environmental Simulator', path: '/simulator', icon: Sliders },
      { name: 'Prediction Probabilities', path: '/probabilities', icon: BarChart3 }
    ]
  },
  {
    title: 'Drift & Adaptation',
    items: [
      { name: 'Drift Detection (KS/MMD)', path: '/drift', icon: TrendingDown },
      { name: 'Model Degradation', path: '/degradation', icon: AlertTriangle },
      { name: 'Model Adaptation', path: '/adaptation', icon: GitPullRequest },
      { name: 'Safety Verification', path: '/safety', icon: ShieldAlert, badge: 'Gate' }
    ]
  },
  {
    title: 'Analytics & Management',
    items: [
      { name: 'Model Benchmark (CNN vs YOLO)', path: '/benchmark', icon: Scale, badge: '98.4%' },
      { name: 'Performance Analytics', path: '/analytics', icon: LineChart },
      { name: 'Prediction History', path: '/history', icon: History },
      { name: 'GTSRB Dataset (43 Cls)', path: '/dataset', icon: Database },
      { name: 'Model Checkpoints', path: '/models', icon: Box },
      { name: 'Weather Monitoring', path: '/weather', icon: CloudSun },
      { name: 'A/B Experiments', path: '/experiments', icon: FlaskConical }
    ]
  },
  {
    title: 'System & Diagnostics',
    items: [
      { name: 'Settings & Connection Test', path: '/settings', icon: Settings },
      { name: 'Frontend System Check', path: '/system-check', icon: CheckCircle2, badge: 'QA' }
    ]
  }
];

export const Sidebar: React.FC = () => {
  return (
    <aside className="w-64 bg-slate-900/95 border-r border-slate-800 flex flex-col h-[calc(100vh-4rem)] sticky top-16 select-none overflow-y-auto">
      <div className="p-4 space-y-6">
        {navSections.map((section, idx) => (
          <div key={idx} className="space-y-1">
            <h3 className="px-3 text-[11px] font-semibold text-slate-500 uppercase tracking-wider font-mono">
              {section.title}
            </h3>
            <div className="space-y-0.5 pt-1">
              {section.items.map((item) => {
                const Icon = item.icon;
                return (
                  <NavLink
                    key={item.path}
                    to={item.path}
                    className={({ isActive }) => `
                      flex items-center justify-between px-3 py-2 rounded-lg text-xs font-medium transition-all
                      ${isActive 
                        ? 'bg-brand-600 text-white shadow-md shadow-brand-600/20 font-semibold' 
                        : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'}
                    `}
                  >
                    <div className="flex items-center space-x-2.5 truncate">
                      <Icon className="w-4 h-4 shrink-0" />
                      <span className="truncate">{item.name}</span>
                    </div>
                    {item.badge && (
                      <span className="text-[10px] font-mono px-1.5 py-0.2 rounded bg-slate-800 text-brand-300 border border-slate-700/60 font-medium">
                        {item.badge}
                      </span>
                    )}
                  </NavLink>
                );
              })}
            </div>
          </div>
        ))}
      </div>
      
      <div className="mt-auto p-4 border-t border-slate-800/80 bg-slate-950/40">
        <div className="text-[11px] text-slate-400 space-y-1">
          <div className="flex justify-between items-center">
            <span>GTSRB Classes:</span>
            <span className="font-mono text-slate-200 font-bold">43</span>
          </div>
          <div className="flex justify-between items-center">
            <span>Architecture:</span>
            <span className="font-mono text-slate-200">TrafficSignCNN</span>
          </div>
          <div className="flex justify-between items-center">
            <span>Drift Metric:</span>
            <span className="font-mono text-brand-400">KS-FDR + MMD</span>
          </div>
        </div>
      </div>
    </aside>
  );
};
