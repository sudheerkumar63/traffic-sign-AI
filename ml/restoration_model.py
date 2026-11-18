"""
AI-Powered Deep Neural Network for Traffic Sign Image Restoration.
Implements:
- Multi-Scale Dilated Residual Channel Attention Network (RCAN / RCAB-UNet)
- Native PyTorch architecture with global residual skip connections
- Dedicated to traffic sign deblurring, denoising, contrast recovery, and super-resolution
- Strict color balance and shape preservation (clamp(x + residual, 0, 1)) without generative hallucination
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Optional


class ChannelAttention(nn.Module):
    """
    Squeeze-and-Excitation Channel Attention.
    Selectively amplifies high-frequency edge channels (symbols, text, borders)
    while damping sensor noise and atmospheric scattering channels.
    """
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        reduced = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class RCABlock(nn.Module):
    """Residual Channel Attention Block for detail and edge recovery."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.ca = ChannelAttention(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.conv2(self.act(self.conv1(x)))
        res = self.ca(res)
        return x + res


class TrafficSignRestorationCNN(nn.Module):
    """
    Deep Residual Channel-Attention Restoration Network for Traffic Signs.
    Restores blurry, rainy, noisy, foggy, dark, and low-resolution traffic sign images.
    Preserves original colors, borders, arrows, numbers, and geometric shapes.
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 3, base_channels: int = 36):
        super().__init__()
        
        # 1. Shallow feature extraction
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # 2. Multi-scale dilated convolutions (captures fine symbols + sign boundaries)
        self.d1 = nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1, dilation=1)
        self.d2 = nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=2, dilation=2)
        self.fuse_multiscale = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # 3. Downsampling / multi-scale feature encoder
        self.down = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # 4. Deep Bottleneck RCABlocks
        self.bottleneck1 = RCABlock(base_channels * 2)
        self.bottleneck2 = RCABlock(base_channels * 2)
        
        # 5. Upsampling decoder
        self.up_conv = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # 6. Fusion & Output Residual Projection
        self.tail = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            RCABlock(base_channels),
            nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)
        )
        
        # Zero-centered residual initialization
        nn.init.zeros_(self.tail[-1].weight)
        if self.tail[-1].bias is not None:
            nn.init.zeros_(self.tail[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Shallow features
        h0 = self.head(x)
        
        # Multi-scale features (dilation 1 & 2)
        h_ms = self.fuse_multiscale(torch.cat([self.d1(h0), self.d2(h0)], dim=1))
        
        # Downscale & Bottleneck
        h_down = self.down(h_ms)
        h_mid = self.bottleneck2(self.bottleneck1(h_down))
        
        # Upscale & Skip Fusion
        h_up = F.interpolate(h_mid, size=x.shape[2:], mode="bilinear", align_corners=False)
        h_up = self.up_conv(h_up)
        
        # Predict zero-centered residual perturbation (bounded by tanh to prevent pixel blow-out)
        delta = self.tail(torch.cat([h_ms, h_up], dim=1))
        delta = torch.tanh(delta) * 0.35
        
        # Global residual learning: Output = clamp(Input + Delta, 0.0, 1.0)
        # Avoids sigmoid dynamic range crushing; preserves pure blacks, pure whites, and exact colors
        restored = torch.clamp(x + delta, 0.0, 1.0)
        return restored


def load_ai_restoration_model(
    model_path: str = "model_weights/ai_restoration_net.pt",
    device: str = "cpu"
) -> TrafficSignRestorationCNN:
    """Loads pretrained AI restoration model or initializes architecture."""
    model = TrafficSignRestorationCNN().to(device)
    if os.path.exists(model_path):
        try:
            state_dict = torch.load(model_path, map_location=device, weights_only=True)
            model.load_state_dict(state_dict)
            model.eval()
            print(f"[AI Restorer] Pretrained weights loaded successfully from {model_path}")
        except Exception as e:
            print(f"[AI Restorer] Warning: Failed to load weights ({e}), using initialized net.")
            model.eval()
    else:
        print(f"[AI Restorer] Notice: No checkpoint found at {model_path}. Using initial weights.")
        model.eval()
    return model


def restore_image_ai(
    model: TrafficSignRestorationCNN,
    bgr_img: np.ndarray,
    device: str = "cpu"
) -> np.ndarray:
    """
    Runs real AI-powered neural image restoration on a BGR image.
    Fully convolutional: preserves original resolution, aspect ratio, and color channels.
    """
    model.eval()
    orig_h, orig_w = bgr_img.shape[:2]
    
    # Ensure minimum dimension of 32 for downsampling
    target_h = max(32, orig_h)
    target_w = max(32, orig_w)
    
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    if target_h != orig_h or target_w != orig_w:
        proc_rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    else:
        proc_rgb = rgb
        
    # Tensor conversion [0, 1] in shape (1, 3, H, W)
    tensor = torch.from_numpy(proc_rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    tensor = tensor.to(device)
    
    with torch.no_grad():
        restored_tensor = model(tensor)
        
    restored_np = restored_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    restored_np = (np.clip(restored_np, 0.0, 1.0) * 255.0).astype(np.uint8)
    
    # Restore exact original dimensions if padded/resized
    if restored_np.shape[:2] != (orig_h, orig_w):
        restored_np = cv2.resize(restored_np, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
        
    return cv2.cvtColor(restored_np, cv2.COLOR_RGB2BGR)
