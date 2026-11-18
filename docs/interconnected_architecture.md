# Unified Interconnected Architecture Blueprint

### Deep Learning Model Degradation Detection and Adaptation for Traffic Sign Recognition under Environmental Drift

---

## 1. High-Level Architecture Overview

The system operates as a single, fully interconnected architecture sharing **one Python FastAPI backend**, **one shared relational database (PostgreSQL/SQLite)**, and **one active trained PyTorch GTSRB CNN model (`active_model.pt`)**. Both the React Web application and the native Flutter Android mobile application connect to this unified backend.

```mermaid
graph TD
    subgraph Clients["Frontend Clients"]
        WEB["React 18 / Vite / TypeScript Web App<br/>(Tailwind CSS, Lucide, Recharts)"]
        MOBILE["Flutter / Dart Android App<br/>(ImagePicker, Provider, Custom Canvas)"]
    end

    subgraph API["Central FastAPI Gateway (Port 8000)"]
        AUTH["JWT Authentication & RBAC<br/>(/api/auth)"]
        PRED_EP["Inference & Dual-Branch Pipeline<br/>(/api/predict, /api/predict/json)"]
        CAM_EP["Camera Stream & ROI Processor<br/>(/api/camera/frame, /ws/live)"]
        RESTORE_EP["AI Neural Restoration<br/>(/api/enhance)"]
        DRIFT_EP["Statistical Drift Telemetry<br/>(/api/drift/status, /api/drift/evaluate)"]
        DEGRAD_EP["Degradation Monitoring & Alerts<br/>(/api/degradation/status, /api/degradation/alerts)"]
        ADAPT_EP["Selective CNN Fine-Tuning<br/>(/api/adaptation/train, /api/safety/verify)"]
        WEATHER_EP["Dual-Source Weather Integration<br/>(/api/weather)"]
        HIST_EP["History & System Analytics<br/>(/api/history, /api/analytics/summary)"]
        HEALTH_EP["System Health Diagnostics<br/>(/api/health, /api/system/test-connections)"]
    end

    subgraph CoreML["Machine Learning & Computer Vision Subsystem"]
        DETECTOR["Sign ROI Localizer & Frame Skimmer<br/>(ml/detector.py: HSV, Contours, Reticle)"]
        CNN["PyTorch 43-Class GTSRB CNN<br/>(ml/model.py: active_model.pt - 98.38% Acc)"]
        RESTORER["AI Deep Residual U-Net Restorer<br/>(ml/restoration_model.py + CLAHE)"]
        DRIFT_ENG["Statistical Drift Engine<br/>(ml/drift.py: Multivariate MMD + 2-Sample KS)"]
        DEGRAD_MON["Degradation Monitor<br/>(ml/adaptation.py: Entropy, Margin, Confidence)"]
        ADAPTER["Domain Adaptation Engine<br/>(ml/adaptation.py: Selective Freeze + Verification)"]
    end

    subgraph Database["Shared Relational Database (SQLAlchemy)"]
        T_USERS["users"]
        T_PRED["predictions (Upload & Camera History)"]
        T_MODELS["model_versions"]
        T_DRIFT["drift_events"]
        T_ALERTS["degradation_alerts"]
        T_ADAPT["adaptation_jobs"]
        T_SAFETY["safety_verifications"]
        T_LOGS["connection_test_logs"]
    end

    subgraph External["External Services"]
        OPEN_METEO["Open-Meteo Meteorological API<br/>(Frankfurt GTSRB Region & GPS)"]
    end

    %% Client to API Connections
    WEB -->|HTTP REST & WebSockets| API
    MOBILE -->|HTTP REST & WebSockets| API

    %% API Internal Routing
    PRED_EP --> DETECTOR
    CAM_EP --> DETECTOR
    DETECTOR --> RESTORER
    DETECTOR --> CNN
    RESTORER --> CNN
    CNN --> DRIFT_ENG
    CNN --> DEGRAD_MON
    DEGRAD_MON -.->|Triggers Alert| ADAPT_EP
    ADAPT_EP --> ADAPTER
    ADAPTER --> CNN
    WEATHER_EP --> OPEN_METEO

    %% Database Persistence
    AUTH --> T_USERS
    PRED_EP --> T_PRED
    CAM_EP --> T_PRED
    DRIFT_EP --> T_DRIFT
    DEGRAD_EP --> T_ALERTS
    ADAPT_EP --> T_ADAPT
    ADAPT_EP --> T_MODELS
    ADAPT_EP --> T_SAFETY
    HEALTH_EP --> T_LOGS
    HIST_EP --> T_PRED
```

---

## 2. Component Communication Matrix

| Source Component | Target Component | Protocol | Data Exchanged | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Web Frontend** | `POST /api/predict` | HTTP Multipart/Form | Image File, `enhance=True`, `source="upload"` | Triggers dual-branch recognition (Original vs AI-Enhanced). |
| **Mobile Frontend** | `POST /api/predict` | HTTP Multipart/Form | Raw camera photo/gallery bytes, `enhance=true` | Evaluates dual-branch prediction on captured mobile sign. |
| **Web / Mobile Camera** | `POST /api/camera/frame` | HTTP JSON | Base64 JPEG frame | Continuous live frame inference with ROI detection and duplicate skip. |
| **Web / Mobile Viewfinder**| `WS /ws/live` | WebSocket JSON | Base64 JPEG frame stream | High-speed bidirectional frame inference with low latency. |
| **Central Backend** | `TrafficSignCNN` | Direct PyTorch GPU/CPU | $3 \times 48 \times 48$ Normalized Tensor | Evaluates logits, softmax probabilities, and 128-d latent features. |
| **Central Backend** | `TrafficSignRestorationCNN` | PyTorch / OpenCV | $3 \times 48 \times 48$ BGR Image | Generates clearer sign image via deep residual restoration and CLAHE. |
| **Central Backend** | `DriftDetector` | In-Memory Feature Buffer | 128-d intermediate feature vectors | Sliding window statistical MMD divergence and Benjamini-Hochberg KS tests. |
| **Central Backend** | `DegradationMonitor` | Metric Ingestion | Confidence, Entropy, Margin | Tracks rolling averages; triggers `DegradationAlert` when confidence $< 0.65$. |
| **Central Backend** | `Open-Meteo API` | HTTPS GET | Latitude, Longitude | Fetches real-time temperature, humidity, precipitation, and visibility. |
| **Central Backend** | Shared Database | SQLAlchemy ORM | SQL Queries / Transactions | Stores all inference records, drift logs, model versions, and health checks. |

---

## 3. End-to-End Interconnected Data Lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant Client as Web / Android Mobile
    participant Gateway as FastAPI Backend
    participant Detector as Sign ROI Localizer
    participant Restorer as AI Restoration Net
    participant CNN as PyTorch GTSRB CNN
    participant Telemetry as Drift & Degradation Engine
    participant Weather as Open-Meteo Weather
    participant DB as Shared Database

    Client->>Gateway: Upload image or Stream camera frame
    Gateway->>Detector: Check duplicate frame hash & detect sign ROI
    alt Duplicate Frame Detected
        Detector-->>Gateway: is_identical = True
        Gateway-->>Client: Return cached prediction (frame_skipped: true)
    else New Frame with Sign ROI
        Detector-->>Gateway: Cropped sign bounding box [x,y,w,h] + quality report
        
        par Branch 1: Original Image Evaluation
            Gateway->>CNN: Evaluate raw cropped sign (TrafficSignCNN forward pass)
            CNN-->>Gateway: Class ID, Conf %, Entropy, Margin, 128-d Latent Features
        and Branch 2: AI Restoration Evaluation
            Gateway->>Restorer: Restore sign (TrafficSignRestorationCNN + CLAHE)
            Restorer-->>Gateway: Enhanced clearer sign image
            Gateway->>CNN: Evaluate enhanced sign (Same TrafficSignCNN forward pass)
            CNN-->>Gateway: Restored Class ID, Conf %, Entropy, Margin
        end

        Gateway->>Gateway: Compare predictions (Δc, class agreement, uncertainty)
        
        par Telemetry & Correlation
            Gateway->>Telemetry: Feed 128-d features to DriftDetector & DegradationMonitor
            Gateway->>Weather: Fetch / update external weather observation
            Gateway->>Gateway: Correlate external weather vs camera optical readability
        and Database Persistence
            Gateway->>DB: Insert PredictionRecord (source, class, confidence, weather, quality)
            opt Degradation Alert Triggered
                Gateway->>DB: Insert DegradationAlert
            end
        end

        Gateway-->>Client: Complete payload (Original Branch, Enhanced Branch, Comparison, Warnings)
    end
```

---

## 4. Key Architectural Guarantees

1. **One Shared Brain**: Neither the website nor the mobile app ever evaluates separate or mocked models. Both invoke the exact PyTorch GTSRB CNN (`model_weights/active_model.pt`, 98.38% test accuracy) hosted on the shared FastAPI backend.
2. **Unified Data Integrity**: Every recognition (whether from desktop browser upload, laptop webcam, mobile photo, or mobile gallery) is stored in the central `predictions` table in the shared database. History and analytics reflect all inputs collectively.
3. **True Non-Fabricated Dual Branches**: The original and enhanced branches run independent forward passes through the exact same neural weights. Confidence values reflect honest softmax probabilities without artificial boosting.
4. **Intelligent ROI Detection**: The live camera localizes traffic sign bounding boxes using HSV color segmentation and geometric aspect-ratio filtering, preventing the model from classifying background walls or furniture.
5. **Weather vs. Vision Disambiguation**: Real meteorological data from weather stations is kept separate from computer vision telemetry and synthetic simulator drift, with automated cross-correlation analysis determining whether degradation is caused by external weather or camera sensor artifacts.
