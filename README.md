# Deep Learning Model Degradation Detection and Adaptation for Traffic Sign Recognition under Environmental Drift

A production-grade, research-validated deep learning system that detects accuracy collapse and covariate distribution shift in traffic sign recognition models operating under adverse environmental conditions (rain, fog, glare, low light, motion blur, sensor noise), restores visibility through a 4-view image enhancement pipeline, continuously tracks statistical feature drift, selectively fine-tunes CNN representations, and enforces strict safety verification gates before deployment.

The project connects **both** a responsive **React 18 + Vite Web Application** and a **Native Android Flutter Application** to one shared **FastAPI Python Backend**, one central database (**SQLite / PostgreSQL**), and one real trained **PyTorch 43-Class GTSRB Convolutional Neural Network**.

---

## Architecture Overview

```
                      ┌───────────────────────────────────────────────┐
                      │            Shared FastAPI Backend             │
                      │               (Port 8000)                     │
                      └───────┬───────────────────────────────┬───────┘
                              │                               │
              ┌───────────────┴───────────────┐               │
              ▼                               ▼               ▼
┌───────────────────────────┐   ┌───────────────────────────┐ │
│     Web Application       │   │  Android Mobile App       │ │
│   React 18 + Vite + TS    │   │      Flutter + Dart       │ │
│  Tailwind CSS + Recharts  │   │     Material Design       │ │
│       (Port 5173)         │   │   (Emulator / Device)     │ │
└───────────────────────────┘   └───────────────────────────┘ │
                                                              │
      ┌───────────────────────────────────────────────────────┴───────────────────────────────┐
      │                                                                                       │
      ▼                                       ▼                                               ▼
┌──────────────────────────┐    ┌──────────────────────────┐    ┌──────────────────────────┐
│  PyTorch 43-Class GTSRB  │    │  Image Quality Assessment│    │  Statistical Drift       │
│  Convolutional Neural Net│    │  & 4-View Enhancement    │    │  Engine: 2-Sample KS-FDR │
│  (Latent 128-d Features) │    │  (CLAHE + Bilateral)     │    │  & Multivariate MMD RKHS │
└──────────────────────────┘    └──────────────────────────┘    └──────────────────────────┘
```

---

## Key Features

1. **Real Machine Learning System (GTSRB 43 Classes)**:
   - PyTorch `TrafficSignCNN` model trained on all 43 canonical German Traffic Sign Recognition Benchmark classes.
   - Extracts 128-dimensional latent semantic embeddings.
   - Computes Shannon entropy (uncertainty in bits), prediction margin ($p_{(1)} - p_{(2)}$), and top-5 probability rankings.
   - Real weights saved in `model_weights/baseline_gtsrb_cnn.pt` and `model_weights/active_model.pt`.
2. **Quantitative Image Quality Assessment & AI-Powered 4-View Restoration**:
   - Laplacian variance blur detection, Immerkaer/Donoho sensor noise estimation, LAB lightness/contrast analysis, and dark-channel haze estimation.
   - Deep learning AI restoration network (`TrafficSignRestorationCNN` with Residual Dense Blocks in `model_weights/ai_restoration_net.pt`) paired with Koschmieder atmospheric defogging, bilateral denoising, and CLAHE.
   - Explicit detection of unreadable signs: displays `"Image quality insufficient for reliable recognition."` whenever blur or darkness prevents reliable classification.
   - 4-View comparison: Original Image, Restored Image, Quality Metrics, and Dual-Model GTSRB Recognition with real confidence improvement deltas.
   - Non-destructive: strictly preserves original pixels and shows readability warnings.
3. **Real-Time Camera Recognition**:
   - Web: webcam capture with configurable frame rates and live WebSocket streaming (`/ws/live`).
   - Android: native camera capture, gallery upload, and live backend inference.
4. **Physical Environmental Simulator**:
   - Koschmieder atmospheric scattering model for fog/haze, angled rain streak convolution, radial bloom glare, directional motion blur, and sensor noise.
   - Real-time side-by-side inference comparison between clean and corrupted traffic signs.
5. **Statistical Feature Drift Detection**:
   - 2-sample Kolmogorov-Smirnov test per feature dimension with Benjamini-Hochberg False Discovery Rate (FDR) control.
   - Multivariate Maximum Mean Discrepancy (MMD) in RKHS using an adaptive median-bandwidth Gaussian RBF kernel.
6. **Model Degradation Monitoring & Selective CNN Adaptation**:
   - FIFO rolling window tracking mean confidence, entropy surge, and margin collapse.
   - Selective fine-tuning: freezes shallow feature extractors (Conv Blocks 1 & 2) and trains higher semantic layers with AdamW.
7. **Human-in-the-Loop Safety Verification**:
   - 6-condition test benchmark suite (`val_clear`, `val_rain`, `val_fog`, `val_glare`, `val_blur`, `val_lowlight`).
   - Strict clear-weather regression checks ($\le 3\%$ allowable drop).
   - Dedicated Approve, Reject, and Instant Rollback governance.
8. **Real-Time Backend Connection Audit**:
   - Dedicated "Test All Connections" audit tool that tests backend, database, PyTorch model, weather API, and WebSockets.

---

## Prerequisites

Before starting, ensure the following are installed on your workstation:
- **Python**: Version 3.10, 3.11, or 3.12 (`python --version`)
- **Node.js**: Version 18.x, 20.x, or 22.x with npm (`node --version`, `npm --version`)
- **Flutter SDK**: Version 3.19+ with Dart (`flutter --version`) *(required only for Android mobile app)*
- **Git**: (`git --version`)
- **Docker & Docker Compose**: *(optional, for containerized production deployment)*

---

## Step-by-Step Local Setup Guide

Follow these steps to run the complete stack locally using separate terminal windows.

### Step 1: Open VS Code & Project Directory
Open Visual Studio Code in the project directory:
```bash
cd "c:\Users\sudhe\Desktop\traffic sign monitor"
code .
```

---

### Step 2: Set Up & Launch the FastAPI Backend (Terminal 1)

1. Open a new terminal in VS Code (`Ctrl + Shift + \`` or `Terminal` -> `New Terminal`).
2. Verify Python environment:
   ```powershell
   python --version
   ```
3. Install required Python packages:
   ```powershell
   python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   python -m pip install fastapi uvicorn[standard] sqlalchemy pydantic opencv-python-headless pillow numpy scipy scikit-learn httpx requests pyjwt python-multipart pytest
   ```
4. Verify or generate model checkpoints and benchmark datasets:
   ```powershell
   python ml/train.py
   ```
   *(This trains the PyTorch model on GTSRB sign geometries and saves weights to `model_weights/baseline_gtsrb_cnn.pt` and `model_weights/reference_features.npy`)*.
5. Run backend automated integration and AI restoration tests:
   ```powershell
   python -m pytest tests/ -v
   ```
   *(All 19 automated integration and image restoration tests should pass)*.
6. Launch the FastAPI server:
   ```powershell
   uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
   ```
7. Verify backend is active:
   - Open [http://localhost:8000/health](http://localhost:8000/health) in your browser.
   - You should see `{"status":"healthy","database":"connected","model_loaded":true,"model_version":"v1.0.0-baseline"}`.
   - Interactive Swagger API docs are available at [http://localhost:8000/docs](http://localhost:8000/docs).

> Keep this terminal running!

---

### Step 3: Set Up & Launch the Web Application (Terminal 2)

1. Open a second terminal window in VS Code (`Terminal` -> `New Terminal`).
2. Navigate into the `web` folder:
   ```powershell
   cd web
   ```
3. Install npm dependencies:
   ```powershell
   cmd.exe /c "npm install"
   ```
4. Build the production bundle to verify types and compilation:
   ```powershell
   cmd.exe /c "npm run build"
   ```
5. Start the Vite local development server:
   ```powershell
   cmd.exe /c "npm run dev"
   ```
6. Open your browser and navigate to:
   - **URL:** [http://localhost:5173](http://localhost:5173)
7. Log into the application:
   - **Username:** `admin`
   - **Password:** `admin123`

> Keep this terminal running!

---

### Step 4: Set Up & Launch the Android Mobile App (Terminal 3)

1. Open a third terminal in VS Code (`Terminal` -> `New Terminal`).
2. Navigate into the `mobile` folder:
   ```powershell
   cd mobile
   ```
3. Verify Flutter dependencies and run Dart code analysis:
   ```powershell
   cmd.exe /c "flutter analyze --no-version-check"
   cmd.exe /c "flutter test --no-version-check"
   ```
4. Connect an Android device with USB debugging enabled or launch an Android Emulator from Android Studio.
5. Launch the Flutter mobile application:
   ```powershell
   cmd.exe /c "flutter run --no-version-check"
   ```
   *Note for Android Emulator:* The mobile app defaults to `http://10.0.2.2:8000` which maps to your workstation's `localhost:8000`. If running on a physical phone on the same Wi-Fi network, navigate to the **Settings** screen in the mobile app and update the backend URL to your computer's local IP address (e.g. `http://192.168.1.50:8000`).

---

## How to Test and Use Each Feature

### 1. Dedicated Backend Connection Audit
- On Web: Click **System Connection Check** in the left sidebar or the top connection pill.
- Click the blue **Test All Connections** button.
- The system will immediately run genuine live checks against:
  - FastAPI REST backend
  - SQLite/PostgreSQL Database
  - PyTorch GTSRB Model in memory
  - Open-Meteo Weather API
  - WebSocket Live Stream (`/ws/live`)
- Results display exact latency in milliseconds and pass/fail indicators.

### 2. Traffic Sign Recognition (Image Upload & Gallery)
- Navigate to **Traffic Sign Recognition** (`/recognition`).
- Drag-and-drop any traffic sign photo (or click sample presets: Stop Sign, Speed Limit 30, Yield, No Entry, Turn Right).
- View Top-1 Prediction, Softmax probability distribution chart, Shannon entropy, prediction margin, and inference latency in milliseconds.

### 3. Four-View Image Enhancement Pipeline
- Navigate to **Image Enhancement** (`/enhancement`).
- Upload a degraded or adverse-weather sign image.
- Four simultaneous views are displayed:
  1. **Original Image**: Preserved source pixels.
  2. **Enhanced Image**: Bilateral filtering + CLAHE + unsharp masking result.
  3. **Image Quality Metrics**: Blur variance, noise $\sigma$, lightness mean, contrast standard deviation, and dark-channel haze.
  4. **Recognition Comparison**: Clear comparison of prediction class and confidence before vs after enhancement.

### 4. Real-Time Camera Recognition
- Navigate to **Live Camera** (`/camera`).
- Grant camera permissions in your browser.
- Select your capture interval (100ms, 250ms, 500ms, or 1000ms).
- Toggle image enhancement if operating in low-light or foggy conditions.
- Observe live bounding predictions streamed via WebSocket with inference timestamps.

### 5. Physical Environmental Simulator
- Navigate to **Environmental Simulator** (`/simulator`).
- Choose a sign preset (e.g., Stop Sign).
- Select an atmospheric preset:
  - **Clear Weather**: $0\%$ rain, $0\%$ fog, $0\%$ blur.
  - **Heavy Rain**: $85\%$ rain streaks, $35\%$ mist, $-25$ brightness.
  - **Dense Fog**: Koschmieder scattering with $85\%$ fog factor.
  - **Night / Low-Light**: $-80$ brightness, $65\%$ sensor noise.
  - **Headlight Glare**: $90\%$ radial bloom glare.
  - **High-Velocity Motion Blur**: $85\%$ directional streak blur.
- Click **Run Environmental Simulation**.
- Review the resulting confidence drop, entropy increase, margin shrinkage, and $L_2$ feature drift distance.

### 6. Statistical Drift Detection
- Navigate to **Drift Detection** (`/drift`).
- View the 128-dimensional CNN latent feature distributions.
- Click **Run KS & MMD Drift Test**.
- The statistical engine runs two-sample Kolmogorov-Smirnov tests across all 128 dimensions, applies the Benjamini-Hochberg False Discovery Rate correction ($Q = 0.05$), and computes Maximum Mean Discrepancy (MMD) with an adaptive median RBF kernel.
- View the drifted feature dimension chart and statistical summary.

### 7. Model Degradation & Adaptation
- Navigate to **Model Degradation** (`/degradation`) to inspect rolling degradation alerts.
- Navigate to **Model Adaptation** (`/adaptation`).
- Click **Start Selective Fine-Tuning Adaptation**.
- The backend freezes early convolutional layers (Blocks 1 & 2) to preserve edge/color filters, and fine-tunes higher layers on corrupted validation samples.
- The adapted checkpoint is saved as a staged candidate (`candidate_adapted.pt`).

### 8. Safety Verification & Governance
- Navigate to **Safety Verification** (`/safety`).
- Click **Run Multi-Condition Verification Suite**.
- The system evaluates the candidate model against all 6 validation suites (`val_clear`, `val_rain`, `val_fog`, `val_glare`, `val_blur`, `val_lowlight`).
- It validates the clear-weather regression constraint ($\le 3\%$).
- If accepted, the **Approve & Deploy Model** button activates.
- If field anomalies occur, click **Rollback to Baseline** to instantly revert to `baseline_gtsrb_cnn.pt`.

---

## Official GTSRB Benchmark Dataset & Verification

The project is integrated with and verified against the **complete, official German Traffic Sign Recognition Benchmark (GTSRB)** dataset published by the Institut für Neuroinformatik (INI):

| Dataset Split | Image Count | Format | Annotation Source | Split Ratio |
| :--- | :--- | :--- | :--- | :--- |
| **Official Training Set** | **39,209** | PPM (RGB) | `GT-XXXXX.csv` per class folder | **75.64%** |
| **Official Final Test Set** | **12,630** | PPM (RGB) | `GT-final_test.csv` ground truth | **24.36%** |
| **Total Benchmark** | **51,839** | PPM (RGB) | Complete 43-class taxonomy | **100.00%** |

### Verified Official Download Archives:
- `GTSRB_Final_Training_Images.zip` (276.3 MB) — Contains all 39,209 training images across 43 classes.
- `GTSRB_Final_Test_Images.zip` (89.0 MB, MD5: `c7e4e6327067d32654124b0fe9e82185`) — Contains all 12,630 test images.
- `GTSRB_Final_Test_GT.zip` (0.1 MB, MD5: `fe31e9c9270bbcd7b84b7f21a9d9d9e5`) — Contains official semicolon-delimited ground-truth labels.

### Dataset Management & Verification Commands:
1. **Download & Verify Archives (Multi-Threaded Resumable Downloader)**:
   ```bash
   python ml/fast_downloader.py
   ```
2. **Verify Dataset Structure & Integrity**:
   ```bash
   python ml/verify_dataset.py
   ```
   *Generates `dataset/gtsrb_official/dataset_verification.json` containing class distributions and split validation.*
3. **Train & Evaluate PyTorch CNN on Full Official Benchmark**:
   ```bash
   python ml/train_official.py
   ```
   *Extracts real canonical photographic thumbnails (`dataset/class_0.png` .. `class_42.png`), trains on 39,209 samples, evaluates on 12,630 test samples, saves 128-d reference feature embeddings (`model_weights/reference_features.npy`), and saves checkpoint weights to `model_weights/baseline_gtsrb_cnn.pt`.*

---

## Production Deployment via Docker Compose

To deploy the entire production stack (PostgreSQL 16 + FastAPI + Nginx + React SPA) with a single command:

1. Ensure Docker Desktop or Docker Engine is running.
2. Navigate to the `deployment/` directory:
   ```bash
   cd deployment
   ```
3. Launch the container cluster:
   ```bash
   docker compose up --build -d
   ```
4. Verify running containers:
   ```bash
   docker compose ps
   ```
5. Access the deployed application:
   - **Web Application:** [http://localhost](http://localhost)
   - **FastAPI Backend:** [http://localhost:8000](http://localhost:8000)
   - **PostgreSQL Database:** Port 5432

To stop the containers:
```bash
docker compose down
```

---

## Troubleshooting Guide

| Issue | Cause | Solution |
| :--- | :--- | :--- |
| `npm.ps1 cannot be loaded because running scripts is disabled` | Windows PowerShell execution policy restriction | Execute npm commands via `cmd.exe /c "npm run ..."` or run PowerShell as Administrator and execute `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`. |
| `Connection refused: localhost:8000` | Backend server is not running | Ensure Terminal 1 is running `uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000`. |
| Mobile app shows `Offline` red status | Mobile device cannot reach `localhost:8000` | On Android emulator use `http://10.0.2.2:8000`. On physical phone, open mobile Settings and enter your computer's Wi-Fi IP address (e.g. `http://192.168.1.X:8000`). |
| `Model is not loaded` | Model weights were not generated | Run `python ml/train.py` from project root to train and persist baseline model checkpoints. |
| Webcam access denied in browser | Browser camera permissions blocked | In browser address bar, click the camera icon and allow camera access for `http://localhost:5173`. |

---

## Research Disclaimer

This project is a scientific research and engineering demonstration of covariate shift detection, optical restoration, and controlled deep learning adaptation. It is not certified for direct integration into safety-critical automotive drive-by-wire or autonomous vehicle control systems without formal ISO 26262 functional safety qualification.
