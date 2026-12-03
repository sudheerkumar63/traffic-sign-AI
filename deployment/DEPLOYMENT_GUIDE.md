# Permanent 24/7 Cloud Deployment Guide

This guide explains how to deploy the **Traffic Sign Recognition & Environmental Drift Monitoring System** to cloud infrastructure so it runs **24 hours a day, 7 days a week**, completely independent of your local laptop.

---

## Architecture Overview

```
                      ┌──────────────────────────────────────┐
                      │      Clients (Web & Android)         │
                      └──────────────────┬───────────────────┘
                                         │ HTTPS (Port 443)
                                         ▼
                      ┌──────────────────────────────────────┐
                      │    Reverse Proxy (Caddy / Nginx)     │
                      │   • Automatic SSL / TLS certificates │
                      └───────┬──────────────────────┬───────┘
                              │ /                    │ /api/ & /ws/
                              ▼                      ▼
           ┌────────────────────────────┐  ┌────────────────────────────┐
           │   React Production SPA     │  │  FastAPI Backend (Docker)  │
           │ • Built with Vite & Nginx  │  │ • PyTorch 43-Class CNN     │
           │ • Environmental Telemetry  │  │ • AI Restoration Net       │
           │ • Dual-Branch Comparison   │  │ • Shannon Entropy & Drift  │
           └────────────────────────────┘  └──────────────┬─────────────┘
                                                          │
                                                          ▼
                                           ┌────────────────────────────┐
                                           │    PostgreSQL Database     │
                                           │ • Persistent Volume        │
                                           │ • Offline Sync Storage     │
                                           └────────────────────────────┘
```

---

## Option 1: Render.com Blueprint (Recommended, Free / Low-Cost)

Render automatically deploys and manages all three services using the [render.yaml](../render.yaml) blueprint file.

### Steps:
1. **Push your code to GitHub**:
   ```bash
   git init
   git add .
   git commit -m "Production cloud deployment setup"
   git branch -M main
   git remote add origin https://github.com/<your-username>/traffic-sign-monitor.git
   git push -u origin main
   ```

2. **Deploy on Render**:
   - Go to [https://dashboard.render.com/blueprints](https://dashboard.render.com/blueprints).
   - Click **"New Blueprint Instance"**.
   - Select your GitHub repository (`traffic-sign-monitor`).
   - Render automatically reads `render.yaml` (region: `singapore`) and provisions:
     1. `traffic-sign-db`: Free managed PostgreSQL database (1 GB SSD, 256 MB RAM).
     2. `traffic-sign-backend`: Free Docker web service (`plan: free`, 512 MB RAM, PyTorch CPU + YOLO11n-cls inference, ephemeral filesystem).
     3. `traffic-sign-web`: Free Render Static Site (`runtime: static`) with global CDN and `VITE_API_URL` pointing to the HTTPS backend.

### Free-Tier Demonstration Limitations (Important)
- **PostgreSQL 30-Day Expiration:** Render Free PostgreSQL databases **expire and are permanently deleted 30 days after creation**. Export data or upgrade to `basic-256mb` (~$6/mo est.) before 30 days for permanent use.
- **Backend Spin-Down (Cold Starts):** Free web services spin down after **15 minutes of inactivity**; the first request after idle takes **30–60+ seconds** while the container boots and loads `TrafficSignCNN` + `YOLO11n-cls`.
- **512 MB RAM Limit:** Simultaneous `TrafficSignCNN` + `YOLO11n-cls` model weights consume ~309 MB RSS (~450–650 MB steady-state). Heavy concurrent uploads or `/api/adaptation/trigger` may trigger out-of-memory (OOM) restarts on `plan: free`; upgrade to `standard` (2 GB RAM) for production reliability.
- **No Persistent Disk on Free Tier:** Render does not support `disk:` attachments on `plan: free`, so runtime files written to `/app/uploads` or `model_weights/` do not persist across container restarts/redeploys.
   - Click **"Apply"**.

3. **Public HTTPS Endpoints Generated**:
   - **Website**: `https://traffic-sign-web-<id>.onrender.com`
   - **Backend API**: `https://traffic-sign-backend-<id>.onrender.com`
   - **Health Check**: `https://traffic-sign-backend-<id>.onrender.com/health`

---

## Option 2: Railway.app (1-Click Deployment)

1. Sign up at [Railway.app](https://railway.app).
2. Click **"New Project"** $\rightarrow$ **"Deploy from GitHub repo"**.
3. Select your repository.
4. Add a **PostgreSQL** database service from Railway's template drawer.
5. In project settings, generate domain names for the backend and web services.

---

## Option 3: VPS Cloud Server (AWS EC2 / DigitalOcean / Hetzner)

For zero cold starts and total performance control (\$4–\$6/month for a 2GB RAM droplet/instance):

1. **Provision a Linux Server** (Ubuntu 22.04 LTS or 24.04 LTS) and install Docker:
   ```bash
   curl -fsSL https://get.docker.com | sh
   sudo usermod -aG docker $USER
   ```

2. **Clone the repository**:
   ```bash
   git clone https://github.com/<your-username>/traffic-sign-monitor.git
   cd traffic-sign-monitor
   ```

3. **Configure Environment Variables**:
   Create a `.env` file in the root:
   ```env
   DOMAIN=your-custom-domain.com
   POSTGRES_DB=traffic_sign_db
   POSTGRES_USER=traffic_user
   POSTGRES_PASSWORD=your_secure_random_password_here
   JWT_SECRET=your_jwt_secret_key_here
   ```

4. **Launch with Caddy Automatic SSL**:
   ```bash
   docker compose -f deployment/docker-compose.prod.yml up -d --build
   ```
   Caddy will automatically request and install a free Let's Encrypt SSL certificate for your domain on ports 80 and 443.

---

## Verifying the Deployment

Run health checks against your public domain:
```bash
# 1. Check Backend Health
curl -s https://<your-backend-domain>/health

# 2. Check React Web Dashboard
curl -sI https://<your-web-domain>

# 3. Test Offline Sync Endpoint
curl -X POST https://<your-backend-domain>/api/sync/predictions \
  -H "Content-Type: application/json" \
  -d '{"client_name":"HealthCheck","records":[]}'
```

---

## Updating the Android Application for Cloud Hosting

Once your permanent cloud URL is live, update the default URL in Flutter:
- In `mobile/lib/services/api_service.dart`, set `_baseUrl`:
  ```dart
  String _baseUrl = 'https://<your-permanent-backend-domain>';
  ```
- Build the final release APK:
  ```bash
  cd mobile
  flutter build apk --release --no-tree-shake-icons
  ```
