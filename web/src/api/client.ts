/**
 * Central REST and WebSocket API Client
 * Supports configurable API base URL, automatic Bearer authentication, and typed responses.
 */

export const getApiBaseUrl = (): string => {
  const raw = (
    localStorage.getItem("backend_url") ||
    ((import.meta as any).env?.VITE_API_URL as string) ||
    ""
  )
    .trim()
    .replace(/\/$/, "");
  if (!raw) return "";
  if (/^https?:\/\//i.test(raw)) return raw;
  const proto = /^(localhost|127\.0\.0\.1)(:|\/|$)/i.test(raw) ? "http" : "https";
  return `${proto}://${raw}`;
};

export const setApiBaseUrl = (url: string) => {
  localStorage.setItem("backend_url", url.trim().replace(/\/$/, ""));
};

const getAuthHeaders = (): Record<string, string> => {
  const token = localStorage.getItem("auth_token");
  const headers: Record<string, string> = {};
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  return headers;
};

export async function apiFetch<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  const base = getApiBaseUrl();
  const url = `${base}${endpoint}`;
  
  const headers: Record<string, string> = {
    ...getAuthHeaders(),
    ...(options.headers as Record<string, string> || {})
  };

  if (!(options.body instanceof FormData) && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }

  const response = await fetch(url, {
    ...options,
    headers
  });

  if (!response.ok) {
    let errorDetail = "API Request Failed";
    try {
      const errJson = await response.json();
      errorDetail = errJson.detail || errJson.message || JSON.stringify(errJson);
    } catch {
      errorDetail = `HTTP ${response.status}: ${response.statusText}`;
    }
    throw new Error(errorDetail);
  }

  return response.json() as Promise<T>;
}

// Health & Dedicated Connection Test
export const api = {
  getHealth: () => apiFetch<any>("/api/health"),
  testConnections: () => apiFetch<any>("/api/system/test-connections", { method: "POST" }),

  // Auth
  login: (credentials: any) => 
    apiFetch<any>("/api/auth/login", { method: "POST", body: JSON.stringify(credentials) }),
  register: (data: any) => 
    apiFetch<any>("/api/auth/register", { method: "POST", body: JSON.stringify(data) }),
  getMe: () => apiFetch<any>("/api/auth/me"),

  // Predictions & Camera
  predictFile: (formData: FormData) => 
    apiFetch<any>("/api/predict", { method: "POST", body: formData }),
  predictJson: (data: { image_base64: string; enhance?: boolean; source?: string }) => 
    apiFetch<any>("/api/predict/json", { method: "POST", body: JSON.stringify(data) }),
  processCameraFrame: (data: { image_base64: string; source?: string }) => 
    apiFetch<any>("/api/camera/frame", { method: "POST", body: JSON.stringify(data) }),

  // Image Enhancement
  enhanceImage: (formData: FormData) => 
    apiFetch<any>("/api/enhance", { method: "POST", body: formData }),
  enhanceImageJson: (image_base64: string) => {
    const fd = new FormData();
    fd.append("image_base64", image_base64);
    return apiFetch<any>("/api/enhance", { method: "POST", body: fd });
  },

  // Environmental Simulator
  simulateDrift: (params: any) => 
    apiFetch<any>("/api/simulate", { method: "POST", body: JSON.stringify(params) }),

  // Weather & Atmosphere
  getWeather: (lat = 50.1109, lon = 8.6821, loc = "Frankfurt (GTSRB Region)") => 
    apiFetch<any>(`/api/weather?latitude=${lat}&longitude=${lon}&location_name=${encodeURIComponent(loc)}`),

  // Statistical Drift Detection
  getDriftStatus: () => apiFetch<any>("/api/drift/status"),
  evaluateDriftNow: () => apiFetch<any>("/api/drift/evaluate", { method: "POST" }),
  getDriftHistory: () => apiFetch<any>("/api/drift/history"),
  resetDriftBuffer: () => apiFetch<any>("/api/drift/reset", { method: "POST" }),

  // Model Degradation
  getDegradationStatus: () => apiFetch<any>("/api/degradation/status"),
  getDegradationAlerts: () => apiFetch<any>("/api/degradation/alerts"),
  updateDegradationConfig: (config: any) => 
    apiFetch<any>("/api/degradation/config", { method: "POST", body: JSON.stringify(config) }),

  // Model Adaptation & Fine-Tuning
  getAdaptationJobs: () => apiFetch<any>("/api/adaptation/jobs"),
  triggerAdaptation: (req: any) => 
    apiFetch<any>("/api/adaptation/trigger", { method: "POST", body: JSON.stringify(req) }),

  // Safety Verification & Approval
  verifySafety: (modelVersion?: string) => 
    apiFetch<any>(`/api/safety/verify${modelVersion ? `?model_version=${modelVersion}` : ""}`, { method: "POST" }),
  getSafetyResults: () => apiFetch<any>("/api/safety/results"),
  approveModel: (candidateTag: string) => {
    const fd = new FormData();
    fd.append("candidate_tag", candidateTag);
    return apiFetch<any>("/api/safety/approve", { method: "POST", body: fd });
  },
  rollbackModel: () => apiFetch<any>("/api/safety/rollback", { method: "POST" }),

  // Model Management
  getModels: () => apiFetch<any>("/api/models"),
  getActiveModel: () => apiFetch<any>("/api/models/active"),

  // Prediction History & Analytics
  getHistory: (limit = 50, offset = 0, source?: string) => 
    apiFetch<any>(`/api/history?limit=${limit}&offset=${offset}${source ? `&source=${source}` : ""}`),
  getHistoryDetail: (id: number) => apiFetch<any>(`/api/history/${id}`),
  getAnalyticsSummary: () => apiFetch<any>("/api/analytics/summary"),
  getAnalyticsTrends: () => apiFetch<any>("/api/analytics/trends"),

  // Dataset Management
  getClasses: () => apiFetch<any>("/api/dataset/classes"),
  getDatasetStats: () => apiFetch<any>("/api/dataset/stats"),

  // Benchmark Live Comparison
  compareModels: (formData: FormData) =>
    apiFetch<any>("/api/benchmark/compare", { method: "POST", body: formData }),
  compareModelsJson: (data: { image_base64: string; ground_truth_class_id?: number | null }) =>
    apiFetch<any>("/api/benchmark/compare", { method: "POST", body: JSON.stringify(data) })
};

export const createLiveWebSocket = (): WebSocket => {
  const base = getApiBaseUrl();
  let wsUrl = "ws://127.0.0.1:8000/ws/live";
  if (base) {
    wsUrl = base.replace(/^http/, "ws") + "/ws/live";
  } else if (typeof window !== "undefined") {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    wsUrl = `${proto}//${window.location.host}/ws/live`;
  }
  return new WebSocket(wsUrl);
};
