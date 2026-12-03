import React from 'react';
import { Routes, Route, Navigate } from 'react-router-dom';
import { Navbar } from './components/Navbar';
import { Sidebar } from './components/Sidebar';

// Pages
import { DashboardPage } from './pages/DashboardPage';
import { RecognitionPage } from './pages/RecognitionPage';
import { LiveCameraPage } from './pages/LiveCameraPage';
import { EnhancementPage } from './pages/EnhancementPage';
import { SimulatorPage } from './pages/SimulatorPage';
import { ProbabilitiesPage } from './pages/ProbabilitiesPage';
import { DriftPage } from './pages/DriftPage';
import { DegradationPage } from './pages/DegradationPage';
import { AdaptationPage } from './pages/AdaptationPage';
import { SafetyPage } from './pages/SafetyPage';
import { AnalyticsPage } from './pages/AnalyticsPage';
import { HistoryPage } from './pages/HistoryPage';
import { DatasetPage } from './pages/DatasetPage';
import { ModelsPage } from './pages/ModelsPage';
import { WeatherPage } from './pages/WeatherPage';
import { ExperimentsPage } from './pages/ExperimentsPage';
import { SettingsPage } from './pages/SettingsPage';
import { SystemCheckPage } from './pages/SystemCheckPage';
import { BenchmarkPage } from './pages/BenchmarkPage';

export const App: React.FC = () => {
  return (
    <div className="min-h-screen bg-slate-950 flex flex-col font-sans">
      <Navbar />
      <div className="flex-1 flex overflow-hidden">
        <Sidebar />
        <main className="flex-1 p-6 md:p-8 overflow-y-auto max-w-7xl mx-auto w-full">
          <Routes>
            <Route path="/" element={<DashboardPage />} />
            <Route path="/recognition" element={<RecognitionPage />} />
            <Route path="/camera" element={<LiveCameraPage />} />
            <Route path="/enhancement" element={<EnhancementPage />} />
            <Route path="/simulator" element={<SimulatorPage />} />
            <Route path="/probabilities" element={<ProbabilitiesPage />} />
            <Route path="/drift" element={<DriftPage />} />
            <Route path="/degradation" element={<DegradationPage />} />
            <Route path="/adaptation" element={<AdaptationPage />} />
            <Route path="/safety" element={<SafetyPage />} />
            <Route path="/benchmark" element={<BenchmarkPage />} />
            <Route path="/analytics" element={<AnalyticsPage />} />
            <Route path="/history" element={<HistoryPage />} />
            <Route path="/dataset" element={<DatasetPage />} />
            <Route path="/models" element={<ModelsPage />} />
            <Route path="/weather" element={<WeatherPage />} />
            <Route path="/experiments" element={<ExperimentsPage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="/system-check" element={<SystemCheckPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </main>
      </div>
    </div>
  );
};

export default App;
