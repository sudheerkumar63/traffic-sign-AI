"""
Training script for the AI Traffic Sign Image Restoration Neural Network.
Trains TrafficSignRestorationCNN on paired degraded vs real photographic GTSRB images.
Saves pretrained weights to model_weights/ai_restoration_net.pt.
"""

import os
import glob
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
from typing import Tuple, List

from ml.constants import NUM_CLASSES
from ml.restoration_model import TrafficSignRestorationCNN


def compute_ssim_loss(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Computes differentiable 1.0 - SSIM loss over batch."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    pad = window_size // 2
    mu1 = F.avg_pool2d(img1, window_size, stride=1, padding=pad)
    mu2 = F.avg_pool2d(img2, window_size, stride=1, padding=pad)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.avg_pool2d(img1 * img1, window_size, stride=1, padding=pad) - mu1_sq
    sigma2_sq = F.avg_pool2d(img2 * img2, window_size, stride=1, padding=pad) - mu2_sq
    sigma12 = F.avg_pool2d(img1 * img2, window_size, stride=1, padding=pad) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
    )
    return 1.0 - ssim_map.mean()


class EdgeGradientLoss(nn.Module):
    """Calculates Sobel edge difference to force sharp borders, numbers, and arrows."""
    def __init__(self, device: str = "cpu"):
        super().__init__()
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x.to(device))
        self.register_buffer("sobel_y", sobel_y.to(device))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Convert RGB to grayscale luminance: 0.299R + 0.587G + 0.114B
        pred_gray = 0.299 * pred[:, 0:1] + 0.587 * pred[:, 1:2] + 0.114 * pred[:, 2:3]
        targ_gray = 0.299 * target[:, 0:1] + 0.587 * target[:, 1:2] + 0.114 * target[:, 2:3]
        
        gx_pred = F.conv2d(pred_gray, self.sobel_x, padding=1)
        gy_pred = F.conv2d(pred_gray, self.sobel_y, padding=1)
        gx_targ = F.conv2d(targ_gray, self.sobel_x, padding=1)
        gy_targ = F.conv2d(targ_gray, self.sobel_y, padding=1)
        
        loss_x = F.l1_loss(gx_pred, gx_targ)
        loss_y = F.l1_loss(gy_pred, gy_targ)
        return loss_x + loss_y


def apply_realistic_corruption(rgb_img: np.ndarray) -> np.ndarray:
    """
    Applies stochastic combination of real-world environmental degradations:
    - Optical defocus blur & directional motion blur
    - Additive sensor noise & rain speckle
    - Low-light underexposure (night / twilight)
    - Atmospheric scattering (fog / haze)
    - Downsampling / low camera resolution
    """
    h, w, c = rgb_img.shape
    corrupted = rgb_img.astype(np.float32) / 255.0
    degradation_type = random.choice([
        "blur_only", "noise_only", "low_light", "fog_haze", 
        "blur_noise", "fog_blur", "low_light_noise", "downsample"
    ])
    
    # 1. Optical or Motion Blur
    if degradation_type in ["blur_only", "blur_noise", "fog_blur"]:
        if random.random() < 0.6:
            # Defocus Gaussian blur
            ksize = random.choice([5, 7, 9])
            sigma = random.uniform(1.2, 3.2)
            corrupted = cv2.GaussianBlur(corrupted, (ksize, ksize), sigma)
        else:
            # Directional motion blur kernel
            ksize = random.choice([5, 7, 9])
            kernel = np.zeros((ksize, ksize), dtype=np.float32)
            angle = random.choice([0, 45, 90, 135])
            if angle == 0:
                kernel[ksize // 2, :] = 1.0 / ksize
            elif angle == 90:
                kernel[:, ksize // 2] = 1.0 / ksize
            elif angle == 45:
                for i in range(ksize):
                    kernel[i, i] = 1.0 / ksize
            else:
                for i in range(ksize):
                    kernel[i, ksize - 1 - i] = 1.0 / ksize
            corrupted = cv2.filter2D(corrupted, -1, kernel)

    # 2. Atmospheric Fog / Haze
    if degradation_type in ["fog_haze", "fog_blur"]:
        dark_min = np.min(corrupted, axis=2)
        A = random.uniform(0.70, 0.95)
        transmission = random.uniform(0.35, 0.75)
        corrupted = corrupted * transmission + A * (1.0 - transmission)

    # 3. Low-Light / Underexposure
    if degradation_type in ["low_light", "low_light_noise"]:
        gamma = random.uniform(1.8, 3.2)
        scale = random.uniform(0.35, 0.65)
        corrupted = (corrupted ** gamma) * scale

    # 4. Sensor & Grain Noise
    if degradation_type in ["noise_only", "blur_noise", "low_light_noise"]:
        noise_std = random.uniform(0.04, 0.12)
        noise = np.random.normal(0, noise_std, corrupted.shape).astype(np.float32)
        corrupted = corrupted + noise

    # 5. Low Resolution / Camera Downsampling
    if degradation_type == "downsample":
        factor = random.choice([2, 3])
        low_res = cv2.resize(corrupted, (w // factor, h // factor), interpolation=cv2.INTER_AREA)
        corrupted = cv2.resize(low_res, (w, h), interpolation=cv2.INTER_LINEAR)

    corrupted = np.clip(corrupted * 255.0, 0.0, 255.0).astype(np.uint8)
    return corrupted


class RealGTSRBRestorationDataset(Dataset):
    """
    Loads real photographic GTSRB training images and applies stochastic
    physics-based environmental degradations to create paired (corrupted, clean) sets.
    """
    def __init__(self, samples_per_class: int = 50, patch_size: int = 48):
        self.pairs: List[Tuple[np.ndarray, np.ndarray]] = []
        self.patch_size = patch_size
        
        base_dir = "dataset/gtsrb_official/GTSRB/Final_Training/Images"
        print(f"[Dataset] Loading real photographic GTSRB signs from {base_dir}...")
        
        for cid in range(NUM_CLASSES):
            dir_name = f"{cid:05d}"
            class_path = os.path.join(base_dir, dir_name)
            ppm_files = glob.glob(os.path.join(class_path, "*.ppm"))
            
            if not ppm_files:
                continue
                
            # Randomly sample images from this class
            sampled_files = random.sample(ppm_files, min(samples_per_class, len(ppm_files)))
            
            for fpath in sampled_files:
                bgr = cv2.imread(fpath)
                if bgr is None:
                    continue
                # Resize to standard patch
                clean_rgb = cv2.cvtColor(cv2.resize(bgr, (patch_size, patch_size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                
                # Corrupted training pair
                corrupt_rgb = apply_realistic_corruption(clean_rgb)
                self.pairs.append((corrupt_rgb, clean_rgb))
                
                # Identity clean training pair (crucial for shape, color, and clean signal preservation)
                if random.random() < 0.35:
                    self.pairs.append((clean_rgb, clean_rgb))
                
        print(f"[Dataset] Total real paired samples prepared: {len(self.pairs)}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        corrupt, clean = self.pairs[idx]
        corrupt_t = torch.from_numpy(corrupt).permute(2, 0, 1).float() / 255.0
        clean_t = torch.from_numpy(clean).permute(2, 0, 1).float() / 255.0
        return corrupt_t, clean_t


def train_restoration_model(
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-3,
    samples_per_class: int = 50
) -> str:
    """Trains TrafficSignRestorationCNN on real GTSRB photographic images."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n=======================================================")
    print(f" TRAINING AI TRAFFIC SIGN RESTORATION MODEL ({device})")
    print(f"=======================================================")
    
    start_time = time.time()
    dataset = RealGTSRBRestorationDataset(samples_per_class=samples_per_class, patch_size=48)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    model = TrafficSignRestorationCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    
    edge_loss_fn = EdgeGradientLoss(device=device)
    eps_charb = 1e-3
    
    print(f"[Training] Running {epochs} epochs over {len(dataset)} samples (Batch Size: {batch_size})...")
    model.train()
    
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        epoch_charb = 0.0
        epoch_edge = 0.0
        epoch_ssim = 0.0
        
        for corrupt_b, clean_b in loader:
            corrupt_b = corrupt_b.to(device)
            clean_b = clean_b.to(device)
            
            optimizer.zero_grad()
            restored_b = model(corrupt_b)
            
            # 1. Charbonnier L1 loss (preserves accurate color hue and dynamic range)
            diff = restored_b - clean_b
            charb_loss = torch.mean(torch.sqrt(diff * diff + eps_charb ** 2))
            
            # 2. Edge gradient loss (forces sharp symbols, arrows, borders)
            edge_loss = edge_loss_fn(restored_b, clean_b)
            
            # 3. SSIM loss (forces structural pattern fidelity)
            ssim_loss = compute_ssim_loss(restored_b, clean_b)
            
            # Combined Loss
            total_loss = 0.5 * charb_loss + 0.3 * edge_loss + 0.2 * ssim_loss
            total_loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            
            epoch_loss += total_loss.item()
            epoch_charb += charb_loss.item()
            epoch_edge += edge_loss.item()
            epoch_ssim += ssim_loss.item()
            
        scheduler.step()
        num_batches = len(loader)
        avg_total = epoch_loss / num_batches
        avg_charb = epoch_charb / num_batches
        avg_edge = epoch_edge / num_batches
        avg_ssim = epoch_ssim / num_batches
        
        print(
            f"  Epoch {epoch:2d}/{epochs} - "
            f"Total: {avg_total:.4f} | "
            f"Charbonnier: {avg_charb:.4f} | "
            f"Edge: {avg_edge:.4f} | "
            f"SSIM: {avg_ssim:.4f}",
            flush=True
        )
            
    os.makedirs("model_weights", exist_ok=True)
    save_path = "model_weights/ai_restoration_net.pt"
    torch.save(model.state_dict(), save_path)
    file_size_kb = os.path.getsize(save_path) / 1024
    elapsed = time.time() - start_time
    print(f"[Training] Model successfully trained in {elapsed:.1f}s.")
    print(f"[Training] Saved checkpoint to {save_path} ({file_size_kb:.1f} KB).")
    return save_path


if __name__ == "__main__":
    train_restoration_model()
