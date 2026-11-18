# Architectural & Mathematical Specification
## Deep Learning Model Degradation Detection and Adaptation for Traffic Sign Recognition under Environmental Drift

---

### 1. System Overview & Data Flow
The system is built on a shared, unified architecture connecting a **React/TypeScript Web Application** and a **Flutter Android Application** to a central **FastAPI Backend** powered by **PyTorch**, **OpenCV**, and **SQLAlchemy**.

```mermaid
graph TD
    subgraph Clients
        Web["Web Application (React + Vite + Recharts)"]
        Mobile["Android Mobile Application (Flutter)"]
    end

    subgraph API Gateway & Core Server
        FastAPI["FastAPI REST & WebSocket Server (Port 8000)"]
        Auth["JWT & PBKDF2 Authentication"]
        Weather["Open-Meteo Weather API Integration"]
    end

    subgraph Machine Learning & Image Engine
        CNN["TrafficSignCNN (PyTorch 43 GTSRB Classes)"]
        Quality["Image Quality & 4-View Enhancement Engine"]
        Sim["Koschmieder Environmental Simulator"]
        Drift["Statistical Drift Engine (KS-FDR + MMD)"]
        Adapt["Selective Fine-Tuning & Model Manager"]
        Safety["Safety Verification Benchmark Suite"]
    end

    subgraph Persistence Layer
        DB[("PostgreSQL / SQLite Storage")]
        Weights[("Model Weights & Embeddings Store")]
    end

    Web -->|REST / WS| FastAPI
    Mobile -->|REST| FastAPI
    FastAPI --> Auth
    FastAPI --> Weather
    FastAPI --> CNN
    FastAPI --> Quality
    FastAPI --> Sim
    FastAPI --> Drift
    FastAPI --> Adapt
    FastAPI --> Safety
    FastAPI --> DB
    CNN --> Weights
    Adapt --> Weights
```

---

### 2. Machine Learning System (GTSRB 43 Classes)

#### 2.1 Model Architecture (`TrafficSignCNN`)
The model is a deep convolutional neural network designed specifically for traffic sign classification under varying spatial and environmental perturbations:
1. **Input Layer**: $3 \times 48 \times 48$ normalized RGB image tensor ($\mu=[0.485, 0.456, 0.406], \sigma=[0.229, 0.224, 0.225]$).
2. **Convolutional Block 1**:
   - $\text{Conv2d}(3 \to 32, k=3, p=1)$
   - $\text{BatchNorm2d}(32) + \text{ReLU}$
   - $\text{Conv2d}(32 \to 32, k=3, p=1) + \text{ReLU} + \text{MaxPool2d}(2 \times 2) + \text{Dropout}(0.2)$
3. **Convolutional Block 2**:
   - $\text{Conv2d}(32 \to 64, k=3, p=1)$
   - $\text{BatchNorm2d}(64) + \text{ReLU}$
   - $\text{Conv2d}(64 \to 64, k=3, p=1) + \text{ReLU} + \text{MaxPool2d}(2 \times 2) + \text{Dropout}(0.25)$
4. **Convolutional Block 3**:
   - $\text{Conv2d}(64 \to 128, k=3, p=1)$
   - $\text{BatchNorm2d}(128) + \text{ReLU}$
   - $\text{Conv2d}(128 \to 128, k=3, p=1) + \text{ReLU} + \text{MaxPool2d}(2 \times 2) + \text{Dropout}(0.3)$
5. **Latent Bottleneck & Feature Extraction**:
   - $\text{AdaptiveAvgPool2d}((1, 1)) \to \text{Flatten}$
   - $\text{Linear}(128 \to 128) + \text{ReLU} + \text{Dropout}(0.35)$
   - Produces a **128-dimensional continuous semantic latent embedding** $\mathbf{z} \in \mathbb{R}^{128}$ used for statistical drift computation and representation tracking.
6. **Classification Head**:
   - $\text{Linear}(128 \to 43) \to \text{Logits} \mathbf{l} \in \mathbb{R}^{43}$.
   - Softmax probabilities:
     $$p_i = \frac{e^{l_i}}{\sum_{j=1}^{43} e^{l_j}}$$

#### 2.2 Uncertainty & Decision Metrics
- **Top-1 Confidence**:
  $$c = \max_{i} p_i = p_{(1)}$$
- **Shannon Entropy (Information Spread)**:
  Measured in bits:
  $$H(p) = -\sum_{i=1}^{43} p_i \log_2(p_i + 10^{-12})$$
  Higher entropy indicates severe classification ambiguity caused by environmental degradation.
- **Prediction Margin**:
  Difference between highest and second-highest softmax probabilities:
  $$M(p) = p_{(1)} - p_{(2)}$$
  A narrow margin ($M(p) < 0.25$) signals competitive multi-class confusion.

#### 2.3 Official GTSRB Benchmark Dataset & Verification Architecture
The system supports both local prototyping and the complete official benchmark published by the Institut für Neuroinformatik (INI):
- **Full Benchmark Archive Downloads**:
  - `GTSRB_Final_Training_Images.zip` (276.3 MB) containing 39,209 training samples across 43 classes.
  - `GTSRB_Final_Test_Images.zip` (89.0 MB, MD5: `c7e4e6327067d32654124b0fe9e82185`) containing 12,630 test images.
  - `GTSRB_Final_Test_GT.zip` (0.1 MB, MD5: `fe31e9c9270bbcd7b84b7f21a9d9d9e5`) containing official ground truth labels.
- **Dataset Partition & Class Balance**:
  - Training Set: 39,209 images (75.64% split).
  - Test Set: 12,630 images (24.36% split).
  - Total Images: 51,839 images across 43 canonical traffic sign classes.
- **Automated Verification Engine (`ml/verify_dataset.py`)**:
  - Scans all 43 class subfolders, verifies PPM file counts against official annotations, parses `GT-final_test.csv`, and writes structured verification reports to `dataset/gtsrb_official/dataset_verification.json`.
- **Benchmark Training & Latent Reference Embedding Extraction (`ml/train_official.py`)**:
  - Trains `TrafficSignCNN` on all 39,209 training samples with AdamW and Cosine Annealing.
  - Evaluates on all 12,630 test samples, computing true accuracy, weighted precision, recall, and F1-score.
  - Extracts 128-dimensional latent semantic embeddings into `model_weights/reference_features.npy` used as empirical reference distribution for Kolmogorov-Smirnov and MMD drift detection.
  - Extracts canonical photographic sign thumbnails into `dataset/class_{0..42}.png`.

---

### 3. Image Quality Assessment & 4-View Enhancement Pipeline

#### 3.1 Quantitative Quality Metrics
1. **Blur Estimation (Laplacian Variance)**:
   $$\sigma_{\Delta}^2 = \frac{1}{N-1} \sum_{x, y} \left( \nabla^2 I(x, y) - \mu_{\nabla^2} \right)^2$$
   Images with $\sigma_{\Delta}^2 < 60.0$ trigger blur flags.
2. **Noise Sigma Estimation (Donoho / Immerkaer Estimator)**:
   Estimates high-frequency sensor noise variance robustly using a median absolute deviation (MAD) of the Laplacian:
   $$\sigma_{\text{noise}} = \sqrt{\frac{\pi}{2}} \frac{1}{6(W-2)(H-2)} \sum_{x, y} |I * K_{\text{noise}}|$$
3. **Brightness & Contrast in CIELAB Space**:
   $$L^*(x, y) \in [0, 100], \quad \mu_L = \frac{1}{N} \sum L^*(x, y), \quad \sigma_L = \sqrt{\frac{1}{N} \sum (L^*(x, y) - \mu_L)^2}$$
4. **Haze / Fog Estimation (Dark Channel Prior)**:
   $$J^{\text{dark}}(x) = \min_{c \in \{R,G,B\}} \left( \min_{y \in \Omega(x)} I^c(y) \right)$$
   Dense fog results in elevated dark channel minimum intensities.
5. **Composite Readability Score**:
   $$S_{\text{readability}} = \text{clamp}\left(100 - \left( \max(0, 70 - \sigma_\Delta) \times 0.6 + \sigma_{\text{noise}} \times 1.2 + |\mu_L - 50| \times 0.5 \right), 0, 100\right)$$

#### 3.2 Four-View Image Presentation
1. **View 1: Original Image**: Unaltered pixel buffer strictly preserved without modification.
2. **View 2: AI-Restored Image**: Multi-stage restoration pipeline combining optical physics with deep neural reconstruction:
   - **Atmospheric Scattering Dehazing (Koschmieder Inversion)**:
     $$t(x) = 1 - \omega \min_{c} \left( \min_{y \in \Omega(x)} \frac{I^c(y)}{A^c} \right), \quad J(x) = \frac{I(x) - A}{\max(t(x), t_0)} + A$$
   - **Edge-Preserving Bilateral Denoising**:
     $$I^{\text{bilateral}}(x) = \frac{1}{W_p} \sum_{x_i \in \Omega} I(x_i) \exp\left(-\frac{\|x_i - x\|^2}{2\sigma_s^2}\right) \exp\left(-\frac{\|I(x_i) - I(x)\|^2}{2\sigma_r^2}\right)$$
   - **Luminance CLAHE & Adaptive Gamma**:
     Applied to $L^*$ channel in CIELAB space with clip limit $2.5$ and tile grid $6 \times 6$.
   - **Pretrained AI Neural Restoration CNN (`TrafficSignRestorationCNN`)**:
     A deep residual convolutional autoencoder featuring 3 dense residual blocks with multi-scale skip connections, trained on paired corrupted-clean traffic sign geometries using Charbonnier $L_1$ and $L_2$ gradient loss.
   - **Calibrated Unsharp Deblurring**:
     $$I_{\text{sharp}} = I + 0.35 \cdot (I - G_{\sigma=1.2} * I)$$
3. **View 3: Image-Quality Analysis**: Exact quantitative readouts for blur variance ($\sigma_\Delta^2$), noise standard deviation ($\sigma_{\text{noise}}$), CIELAB mean luminance and contrast standard deviation, dark-channel haze score, composite readability index, and insufficient quality detection (`"Image quality insufficient for reliable recognition."`).
4. **View 4: Dual Recognition & Delta Comparison**: Runs the exact same GTSRB classifier on both original and restored images, reporting Top-1 class, Top-5 softmax candidate distributions, actual confidence, entropy, margin, inference latency in ms, confidence delta ($\Delta c = c_{\text{restored}} - c_{\text{orig}}$), and class stability.

---

### 4. Environmental Simulator

The simulator implements physically-grounded atmospheric and optical degradation:
1. **Fog & Visibility (Koschmieder Scattering Model)**:
   $$I(x) = J(x) e^{-\beta d(x)} + A \left( 1 - e^{-\beta d(x)} \right)$$
   where $J(x)$ is the scene radiance, $\beta$ is the atmospheric extinction coefficient, $d(x)$ is simulated transmission depth, and $A$ is the atmospheric airlight vector ($A \approx [200, 205, 210]$).
2. **Angled Rain & Mist**:
   Linear directional streak kernels convolved with Poisson noise, blended with atmospheric mist scattering.
3. **Radial Headlight Glare**:
   Exponential luminance bloom:
   $$G(x, y) = I_0 \exp\left( -\frac{(x - x_0)^2 + (y - y_0)^2}{2\sigma_{\text{glare}}^2} \right)$$
4. **Directional Motion Blur**:
   Convolution with an oriented 1D blur kernel $H_{\theta, L}$ simulating vehicle velocity relative to roadside signage.

---

### 5. Statistical Drift Detection Engine

Detecting covariate shift in continuous CNN feature representations $\mathbf{z} \in \mathbb{R}^{128}$:

#### 5.1 Kolmogorov-Smirnov (KS) Test with Benjamini-Hochberg FDR
For each feature dimension $d \in \{1, \dots, 128\}$, let $F_{\text{ref}, d}(t)$ be the empirical cumulative distribution function (ECDF) of reference clean features, and $F_{\text{curr}, d}(t)$ be the ECDF of incoming drift samples:
$$D_d = \sup_t |F_{\text{ref}, d}(t) - F_{\text{curr}, d}(t)|$$
The two-tailed asymptotic $p$-value is computed via the Kolmogorov distribution.

**Multiple Testing Correction (Benjamini-Hochberg)**:
To prevent false discoveries across 128 simultaneous hypothesis tests:
1. Sort raw $p$-values in ascending order: $p_{(1)} \le p_{(2)} \le \dots \le p_{(128)}$.
2. For false discovery rate $Q = 0.05$, find largest index $k$ such that:
   $$p_{(k)} \le \frac{k}{128} Q$$
3. All hypotheses with $i \le k$ are declared statistically significant drift dimensions.
4. Dimension drift ratio: $\rho_{\text{drift}} = \frac{k}{128}$.

#### 5.2 Multivariate Maximum Mean Discrepancy (MMD)
To detect non-linear joint dependency shift without relying solely on marginals, MMD maps distributions into a Reproducing Kernel Hilbert Space (RKHS) $\mathcal{H}$ with a Gaussian Radial Basis Function (RBF) kernel:
$$k(\mathbf{x}, \mathbf{x}') = \exp\left( -\frac{\|\mathbf{x} - \mathbf{x}'\|^2}{2\sigma_{\text{med}}^2} \right)$$
where $\sigma_{\text{med}}$ is the median pairwise Euclidean distance across combined samples (the median heuristic).

The unbiased empirical estimate is:
$$\mathrm{MMD}^2(X, Y) = \frac{1}{n(n-1)} \sum_{i=1}^n \sum_{j \neq i}^n k(\mathbf{x}_i, \mathbf{x}_j) - \frac{2}{nm} \sum_{i=1}^n \sum_{j=1}^m k(\mathbf{x}_i, \mathbf{y}_j) + \frac{1}{m(m-1)} \sum_{i=1}^m \sum_{j \neq i}^m k(\mathbf{y}_i, \mathbf{y}_j)$$

---

### 6. Model Degradation Monitoring & Selective Fine-Tuning

#### 6.1 Degradation Trigger Rules
A rolling FIFO window of recent predictions ($N = 25$) continuously monitors:
- $\bar{c}_{\text{window}} < 0.70$ (Mean confidence drop)
- $\bar{H}_{\text{window}} > 1.80\text{ bits}$ (Mean entropy surge)
- $\bar{M}_{\text{window}} < 0.45$ (Mean margin collapse)
- $\rho_{\text{drift}} > 0.20$ or $\mathrm{MMD} > 0.15$ (Statistical feature drift)

When any combination of two criteria is met, a **Degradation Alert** is registered in the database.

#### 6.2 Selective Fine-Tuning Adaptation
To adapt to environmental corruptions while preserving general visual representations:
- **Frozen Layers**: Convolutional Block 1 and Block 2 weights are frozen ($\nabla_{\theta_{\text{early}}} \mathcal{L} = 0$). This retains fundamental edge, corner, and color filter primitives.
- **Trained Layers**: Convolutional Block 3, bottleneck linear layer, and classification head are trained with AdamW ($\text{lr} = 5 \times 10^{-4}$, weight decay $= 10^{-4}$).
- **Staging**: The candidate adapted model is saved as a new checkpoint (`model_weights/candidate_adapted.pt`) and is **never** automatically promoted to production.

---

### 7. Safety Verification & Governance

Before any adapted model can be approved:
1. **Six-Condition Benchmark Evaluation**:
   - `val_clear`: Clean sunny conditions ($N = 43$)
   - `val_rain`: Heavy rainfall streaks ($N = 43$)
   - `val_fog`: Koschmieder atmospheric haze ($N = 43$)
   - `val_glare`: Radial specular bloom ($N = 43$)
   - `val_blur`: High-velocity motion blur ($N = 43$)
   - `val_lowlight`: Extreme nighttime underexposure ($N = 43$)
2. **Clear-Weather Regression Gate**:
   $$\text{Acc}_{\text{adapted}}(\text{val\_clear}) \ge \text{Acc}_{\text{baseline}}(\text{val\_clear}) - \epsilon_{\text{tol}}$$
   where $\epsilon_{\text{tol}} = 0.03$ (maximum allowable 3% regression on clear conditions).
3. **Human-in-the-Loop Approval & Rollback**:
   - The user/administrator must manually inspect the safety report and click **Approve Deployment** or **Reject Adaptation**.
   - If a deployed model demonstrates unexpected field behavior, a single-click **Rollback to Baseline** immediately reactivates `baseline_gtsrb_cnn.pt` in memory and in the database.
