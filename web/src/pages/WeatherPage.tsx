import React, { useState, useEffect } from 'react';
import { 
  CloudSun, CloudRain, CloudFog, Thermometer, Droplets, Eye, 
  RefreshCw, MapPin, Activity, AlertCircle, ShieldCheck
} from 'lucide-react';
import { api } from '../api/client';

export const WeatherPage: React.FC = () => {
  const [weatherData, setWeatherData] = useState<any>(null);
  const [latitude, setLatitude] = useState<number>(50.1109);
  const [longitude, setLongitude] = useState<number>(8.6821);
  const [locationName, setLocationName] = useState<string>('Frankfurt (GTSRB Collection Region)');
  const [loading, setLoading] = useState<boolean>(true);

  const fetchWeather = async () => {
    setLoading(true);
    try {
      const res = await api.getWeather(latitude, longitude, locationName);
      setWeatherData(res);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchWeather();
  }, []);

  const handleUseLocation = () => {
    if (navigator.geolocation) {
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          setLatitude(Number(pos.coords.latitude.toFixed(4)));
          setLongitude(Number(pos.coords.longitude.toFixed(4)));
          setLocationName('Current Geolocation');
          fetchWeather();
        },
        (err) => alert(`Geolocation failed: ${err.message}`)
      );
    }
  };

  const ext = weatherData?.external_weather?.conditions;
  const cam = weatherData?.camera_environmental_analysis;

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">Meteorological & Environmental Monitoring</h1>
          <p className="text-xs text-slate-400 mt-1">
            Dual-source telemetry combining external Open-Meteo atmospheric observations with image-derived optical metrics.
          </p>
        </div>

        <div className="flex items-center space-x-3">
          <button
            onClick={handleUseLocation}
            className="flex items-center space-x-1.5 px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-300 rounded-lg text-xs font-medium border border-slate-700 transition"
          >
            <MapPin className="w-3.5 h-3.5 text-brand-400" />
            <span>Use My GPS</span>
          </button>
          <button
            onClick={fetchWeather}
            className="flex items-center space-x-1.5 px-3 py-1.5 bg-brand-600 hover:bg-brand-500 text-white rounded-lg text-xs font-medium shadow-md transition"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span>Update Weather</span>
          </button>
        </div>
      </div>

      {/* Source Banner & Attribution */}
      <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs text-slate-300">
        <div className="flex items-center space-x-2">
          <span className={`w-2.5 h-2.5 rounded-full ${weatherData?.external_weather?.status === 'ONLINE' ? 'bg-emerald-500' : 'bg-amber-500'}`} />
          <span>Data Source: <strong className="text-white">{weatherData?.external_weather?.source || 'Open-Meteo API'}</strong></span>
        </div>
        <div className="text-slate-400 font-mono text-[11px]">
          Observation Timestamp: {weatherData?.external_weather?.timestamp || '—'}
        </div>
      </div>

      {/* Weather vs Vision Cross-Correlation Banner */}
      {weatherData?.weather_vs_vision_correlation && (
        <div className="p-4 rounded-xl bg-slate-900 border border-brand-500/40 flex items-start space-x-3 shadow-md">
          <ShieldCheck className="w-5 h-5 text-brand-400 shrink-0 mt-0.5" />
          <div className="space-y-1 text-xs">
            <div className="flex items-center space-x-2">
              <span className="font-bold text-white uppercase font-mono tracking-wide">
                Weather vs. Vision Analysis:
              </span>
              <span className="px-2 py-0.5 rounded text-[10px] font-mono font-bold bg-brand-950 text-brand-300 border border-brand-800">
                {weatherData.weather_vs_vision_correlation.status}
              </span>
            </div>
            <p className="text-slate-300 leading-relaxed">
              {weatherData.weather_vs_vision_correlation.description}
            </p>
          </div>
        </div>
      )}

      {/* Grid: Source A (Weather API) vs Source B (Camera Derived) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        
        {/* SOURCE A: EXTERNAL WEATHER (API) */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <div className="flex items-center space-x-2">
              <CloudSun className="w-5 h-5 text-brand-400" />
              <h2 className="text-sm font-semibold text-slate-200">Source A: External Atmospheric Data (Open-Meteo)</h2>
            </div>
            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-brand-950 text-brand-300 border border-brand-800">
              Station Weather
            </span>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="p-3 bg-slate-950 rounded-lg border border-slate-800 space-y-1">
              <div className="flex items-center space-x-1.5 text-slate-400">
                <Thermometer className="w-4 h-4 text-amber-400" />
                <span>Ambient Temperature</span>
              </div>
              <div className="text-xl font-bold text-white font-mono">{ext?.temperature_c ?? 18}°C</div>
            </div>

            <div className="p-3 bg-slate-950 rounded-lg border border-slate-800 space-y-1">
              <div className="flex items-center space-x-1.5 text-slate-400">
                <Droplets className="w-4 h-4 text-blue-400" />
                <span>Relative Humidity</span>
              </div>
              <div className="text-xl font-bold text-white font-mono">{ext?.relative_humidity_pct ?? 60}%</div>
            </div>

            <div className="p-3 bg-slate-950 rounded-lg border border-slate-800 space-y-1">
              <div className="flex items-center space-x-1.5 text-slate-400">
                <CloudRain className="w-4 h-4 text-brand-400" />
                <span>Precipitation Rate</span>
              </div>
              <div className="text-xl font-bold text-white font-mono">{ext?.precipitation_mm ?? 0} mm/h</div>
            </div>

            <div className="p-3 bg-slate-950 rounded-lg border border-slate-800 space-y-1">
              <div className="flex items-center space-x-1.5 text-slate-400">
                <Eye className="w-4 h-4 text-emerald-400" />
                <span>Atmospheric Visibility</span>
              </div>
              <div className="text-xl font-bold text-white font-mono">{ext?.visibility_km ?? 10} km</div>
            </div>
          </div>

          <div className="p-3 bg-slate-950/70 rounded-lg border border-slate-800 flex justify-between items-center text-xs">
            <span className="text-slate-400">Weather Condition Description:</span>
            <span className="font-semibold text-brand-300 font-mono">{ext?.condition_name || 'Clear Sky'}</span>
          </div>
        </div>

        {/* SOURCE B: CAMERA & IMAGE-DERIVED ENVIRONMENTAL METRICS */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <div className="flex items-center space-x-2">
              <Activity className="w-5 h-5 text-emerald-400" />
              <h2 className="text-sm font-semibold text-slate-200">Source B: Camera Environmental Analysis (Live Frames)</h2>
            </div>
            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-800">
              Computer Vision
            </span>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="p-3 bg-slate-950 rounded-lg border border-slate-800 space-y-1">
              <span className="text-slate-400 block text-[10px] uppercase font-mono">Mean Readability</span>
              <div className="text-xl font-bold text-emerald-400 font-mono">{cam?.avg_readability ?? 85}/100</div>
              <span className="text-[10px] text-slate-500">From {cam?.frames_analyzed ?? 0} recent frames</span>
            </div>

            <div className="p-3 bg-slate-950 rounded-lg border border-slate-800 space-y-1">
              <span className="text-slate-400 block text-[10px] uppercase font-mono">Laplacian Blur Variance</span>
              <div className="text-xl font-bold text-white font-mono">{cam?.avg_blur ?? 180}</div>
              <span className="text-[10px] text-slate-500">Higher = sharper boundaries</span>
            </div>

            <div className="p-3 bg-slate-950 rounded-lg border border-slate-800 space-y-1">
              <span className="text-slate-400 block text-[10px] uppercase font-mono">Dark Channel Haze Factor</span>
              <div className="text-xl font-bold text-white font-mono">{cam?.avg_fog ?? 15}</div>
              <span className="text-[10px] text-slate-500">Atmospheric scattering index</span>
            </div>

            <div className="p-3 bg-slate-950 rounded-lg border border-slate-800 space-y-1">
              <span className="text-slate-400 block text-[10px] uppercase font-mono">Luminance (Brightness)</span>
              <div className="text-xl font-bold text-white font-mono">{cam?.avg_brightness ?? 128} / 255</div>
              <span className="text-[10px] text-slate-500">Ambient scene illumination</span>
            </div>
          </div>

          <div className="p-3 bg-slate-950/70 rounded-lg border border-slate-800 text-[11px] text-slate-400 leading-relaxed">
            <strong>Cross-Validation:</strong> Real weather data from meteorological stations is continuously correlated with optical sensor metrics to identify discrepancy indicators.
          </div>
        </div>

      </div>
    </div>
  );
};
