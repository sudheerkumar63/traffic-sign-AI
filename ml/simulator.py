"""
Environmental Drift Simulator
Applies calibrated optical and atmospheric corruptions to traffic sign images:
- Rain simulation (angled rain streaks + mist overlay)
- Fog simulation (Koschmieder atmospheric scattering model)
- Glare simulation (radial specular bloom / oncoming headlight effect)
- Motion blur (directional PSF convolution kernel)
- Low-light / Night (severe illumination drop + sensor Poisson/Gaussian noise)
- Noise corruption (Gaussian & impulse noise)
- Contrast & Brightness attenuation
"""

import cv2
import numpy as np
import random
from typing import Dict, Any, Tuple

def apply_rain(bgr_img: np.ndarray, intensity: float) -> np.ndarray:
    """
    Simulates rain streaks and associated atmospheric mist.
    intensity: 0.0 (none) to 1.0 (heavy rainstorm).
    """
    if intensity <= 0.01:
        return bgr_img
        
    h, w, c = bgr_img.shape
    rain_layer = np.zeros((h, w), dtype=np.uint8)
    num_drops = int(intensity * 150)
    
    for _ in range(num_drops):
        x = random.randint(0, w - 1)
        y = random.randint(0, h - 1)
        length = random.randint(int(5 * intensity), int(16 * intensity + 2))
        angle = random.randint(65, 80)  # slightly tilted
        rad = np.deg2rad(angle)
        x2 = int(x + length * np.cos(rad))
        y2 = int(y + length * np.sin(rad))
        cv2.line(rain_layer, (x, y), (x2, y2), 255, 1)
        
    # Blur the rain drops slightly
    rain_layer = cv2.GaussianBlur(rain_layer, (3, 3), 0)
    
    # Overlay rain onto image
    rain_bgr = cv2.cvtColor(rain_layer, cv2.COLOR_GRAY2BGR)
    img_float = bgr_img.astype(np.float32)
    rain_float = rain_bgr.astype(np.float32) * (0.6 * intensity)
    
    # Also add slight mist/fog desaturation
    mist = np.full_like(img_float, 200.0)
    blended = cv2.addWeighted(img_float, 1.0 - (0.25 * intensity), mist, 0.25 * intensity, 0)
    blended = np.clip(blended + rain_float, 0, 255).astype(np.uint8)
    return blended

def apply_fog(bgr_img: np.ndarray, intensity: float) -> np.ndarray:
    """
    Simulates atmospheric fog using Koschmieder's model:
    I(x) = J(x) * t(x) + A * (1 - t(x))
    where t(x) = exp(-beta * d)
    intensity: 0.0 to 1.0
    """
    if intensity <= 0.01:
        return bgr_img
        
    h, w, c = bgr_img.shape
    # Atmospheric airlight A (whitish-gray fog)
    airlight = 225.0
    
    # Transmission map with slight spatial variation
    transmission = np.exp(-intensity * 2.8)
    
    img_float = bgr_img.astype(np.float32)
    fogged = img_float * transmission + airlight * (1.0 - transmission)
    
    # Add subtle low-frequency atmospheric density gradient
    gradient = np.linspace(0.95, 1.05, h).reshape(h, 1, 1)
    fogged = np.clip(fogged * gradient, 0, 255).astype(np.uint8)
    return fogged

def apply_glare(bgr_img: np.ndarray, intensity: float) -> np.ndarray:
    """
    Simulates high-beam headlights or low-angle sunlight glare with radial bloom.
    intensity: 0.0 to 1.0
    """
    if intensity <= 0.01:
        return bgr_img
        
    h, w, c = bgr_img.shape
    # Center glare near upper or center region
    center_x = int(w * 0.45)
    center_y = int(h * 0.45)
    
    Y, X = np.ogrid[:h, :w]
    dist_sq = (X - center_x) ** 2 + (Y - center_y) ** 2
    max_radius = max(h, w) * 0.65
    
    # Gaussian-like falloff
    glare_mask = np.exp(-dist_sq / (2.0 * (max_radius * 0.5) ** 2))
    glare_mask = np.repeat(glare_mask[:, :, np.newaxis], 3, axis=2)
    
    img_float = bgr_img.astype(np.float32)
    glare_val = 255.0 * intensity * 1.2
    glarified = img_float + glare_mask * glare_val
    return np.clip(glarified, 0, 255).astype(np.uint8)

def apply_motion_blur(bgr_img: np.ndarray, intensity: float) -> np.ndarray:
    """
    Simulates vehicle speed induced linear motion blur using a directional kernel.
    intensity: 0.0 to 1.0
    """
    if intensity <= 0.01:
        return bgr_img
        
    kernel_size = int(3 + intensity * 16)
    if kernel_size % 2 == 0:
        kernel_size += 1
        
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    # Horizontal motion blur line
    kernel[int((kernel_size - 1) / 2), :] = np.ones(kernel_size)
    kernel = kernel / kernel_size
    
    blurred = cv2.filter2D(bgr_img, -1, kernel)
    return blurred

def apply_lighting_and_contrast(
    bgr_img: np.ndarray,
    brightness: float = 0.0,
    contrast: float = 1.0
) -> np.ndarray:
    """
    brightness: -100 to +100
    contrast: 0.2 to 2.0
    """
    img_float = bgr_img.astype(np.float32)
    # Apply contrast around mean luminance 128
    adjusted = (img_float - 128.0) * contrast + 128.0 + brightness
    return np.clip(adjusted, 0, 255).astype(np.uint8)

def apply_noise(bgr_img: np.ndarray, intensity: float) -> np.ndarray:
    """
    Simulates high-ISO sensor noise (Gaussian).
    intensity: 0.0 to 1.0
    """
    if intensity <= 0.01:
        return bgr_img
        
    sigma = intensity * 45.0
    gauss = np.random.normal(0, sigma, bgr_img.shape)
    noisy = bgr_img.astype(np.float32) + gauss
    return np.clip(noisy, 0, 255).astype(np.uint8)

def apply_jpeg_compression(bgr_img: np.ndarray, quality: int) -> np.ndarray:
    """
    Simulates low-bandwidth / low-resolution video compression artifacts.
    quality: 10 (heavily degraded) to 95 (clean).
    """
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), max(5, min(100, quality))]
    result, encimg = cv2.imencode('.jpg', bgr_img, encode_param)
    decimg = cv2.imdecode(encimg, 1)
    return decimg

def run_environmental_simulation(
    bgr_img: np.ndarray,
    params: Dict[str, Any]
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Applies complete pipeline of environmental corruptions.
    """
    simulated = bgr_img.copy()
    
    rain = float(params.get("rain", 0.0))
    fog = float(params.get("fog", 0.0))
    glare = float(params.get("glare", 0.0))
    motion_blur = float(params.get("motion_blur", 0.0))
    brightness = float(params.get("brightness", 0.0))
    contrast = float(params.get("contrast", 1.0))
    noise = float(params.get("noise", 0.0))
    jpeg_quality = int(params.get("jpeg_quality", 90))
    
    # Pipeline execution order mimics real atmospheric physics:
    # 1. Atmospheric scattering (fog)
    if fog > 0:
        simulated = apply_fog(simulated, fog)
        
    # 2. Precipitation (rain)
    if rain > 0:
        simulated = apply_rain(simulated, rain)
        
    # 3. Optical Glare
    if glare > 0:
        simulated = apply_glare(simulated, glare)
        
    # 4. Motion blur from vehicle movement
    if motion_blur > 0:
        simulated = apply_motion_blur(simulated, motion_blur)
        
    # 5. Sensor exposure & contrast
    if brightness != 0.0 or contrast != 1.0:
        simulated = apply_lighting_and_contrast(simulated, brightness, contrast)
        
    # 6. Sensor noise
    if noise > 0:
        simulated = apply_noise(simulated, noise)
        
    # 7. Compression artifacts
    if jpeg_quality < 90:
        simulated = apply_jpeg_compression(simulated, jpeg_quality)
        
    applied_config = {
        "rain": rain,
        "fog": fog,
        "glare": glare,
        "motion_blur": motion_blur,
        "brightness": brightness,
        "contrast": contrast,
        "noise": noise,
        "jpeg_quality": jpeg_quality
    }
    
    return simulated, applied_config

PRESET_CONFIGS = {
    "clear": {
        "name": "Clear Weather (Baseline)",
        "rain": 0.0,
        "fog": 0.0,
        "glare": 0.0,
        "motion_blur": 0.0,
        "brightness": 0.0,
        "contrast": 1.0,
        "noise": 0.0,
        "jpeg_quality": 95
    },
    "heavy_rain": {
        "name": "Heavy Rainstorm",
        "rain": 0.85,
        "fog": 0.35,
        "glare": 0.1,
        "motion_blur": 0.25,
        "brightness": -25.0,
        "contrast": 0.75,
        "noise": 0.4,
        "jpeg_quality": 70
    },
    "dense_fog": {
        "name": "Dense Morning Fog",
        "rain": 0.0,
        "fog": 0.85,
        "glare": 0.15,
        "motion_blur": 0.1,
        "brightness": 15.0,
        "contrast": 0.45,
        "noise": 0.2,
        "jpeg_quality": 75
    },
    "night_low_light": {
        "name": "Night / Low Illumination",
        "rain": 0.0,
        "fog": 0.1,
        "glare": 0.0,
        "motion_blur": 0.35,
        "brightness": -80.0,
        "contrast": 0.65,
        "noise": 0.65,
        "jpeg_quality": 60
    },
    "headlight_glare": {
        "name": "Oncoming Headlight Glare",
        "rain": 0.0,
        "fog": 0.15,
        "glare": 0.9,
        "motion_blur": 0.15,
        "brightness": 35.0,
        "contrast": 1.3,
        "noise": 0.2,
        "jpeg_quality": 80
    },
    "motion_blur": {
        "name": "High-Speed Motion Blur",
        "rain": 0.0,
        "fog": 0.0,
        "glare": 0.0,
        "motion_blur": 0.85,
        "brightness": 0.0,
        "contrast": 0.9,
        "noise": 0.1,
        "jpeg_quality": 80
    }
}
