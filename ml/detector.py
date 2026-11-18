"""
Traffic Sign Detection and ROI Localization Module for Live Camera Frames.
Provides:
1. Multi-color & geometric sign candidate localization (Red, Blue, Yellow, High-contrast).
2. Reticle-prioritized bounding box extraction with margin padding.
3. Frame difference hashing to avoid redundant inference on identical video frames.
4. Optical quality assessment on the localized sign patch.
"""

import cv2
import numpy as np
from PIL import Image
from typing import Dict, Any, Tuple, Optional, List


def compute_frame_difference(
    bgr_current: np.ndarray,
    bgr_previous: Optional[np.ndarray],
    threshold: float = 2.0
) -> Tuple[bool, float]:
    """
    Computes downsampled mean absolute difference between consecutive frames.
    Returns (is_identical, diff_value).
    """
    if bgr_previous is None:
        return False, 100.0
    
    # Downsample to 64x64 grayscale for fast comparison
    g_curr = cv2.resize(cv2.cvtColor(bgr_current, cv2.COLOR_BGR2GRAY), (64, 64))
    g_prev = cv2.resize(cv2.cvtColor(bgr_previous, cv2.COLOR_BGR2GRAY), (64, 64))
    
    diff = float(np.mean(np.abs(g_curr.astype(np.float32) - g_prev.astype(np.float32))))
    is_identical = diff < threshold
    return is_identical, round(diff, 2)


def detect_traffic_sign_roi(
    bgr_image: np.ndarray,
    reticle_crop_ratio: float = 0.65
) -> Dict[str, Any]:
    """
    Detects and crops traffic signs in live camera frames.
    
    Strategy:
    1. Color-space thresholding in HSV for prominent GTSRB sign pigments:
       - Red: Rings (speed limits, prohibitions), Triangles (danger/warnings), Octagons (Stop)
       - Blue: Circles (mandatory directions, roundabouts)
       - Yellow: Diamonds (priority roads)
    2. Contour extraction and geometric filtering (aspect ratio ~ 1.0, minimum size).
    3. Reticle Center Fallback: If no distinct sign contour is detected but the center reticle
       contains high texture/edges, extracts center region.
    4. False Positive Rejection: If the scene is flat background (plain wall, desk, ceiling)
       with no sign features, reports sign_detected = False to avoid classifying room clutter.
    """
    H, W, _ = bgr_image.shape
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    
    # Color masks
    # Red has two wraps in HSV
    lower_red1 = np.array([0, 60, 50])
    upper_red1 = np.array([12, 255, 255])
    lower_red2 = np.array([168, 60, 50])
    upper_red2 = np.array([180, 255, 255])
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)
    
    # Blue mask
    lower_blue = np.array([95, 60, 45])
    upper_blue = np.array([135, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Yellow mask
    lower_yellow = np.array([15, 65, 65])
    upper_yellow = np.array([36, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    combined_mask = cv2.bitwise_or(mask_red, cv2.bitwise_or(mask_blue, mask_yellow))
    
    # Morphological cleaning
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    
    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    candidate_boxes = []
    min_area = max(400, int((H * W) * 0.003))  # At least 0.3% of camera frame
    max_area = int((H * W) * 0.85)             # At most 85% of camera frame
    
    center_x, center_y = W / 2.0, H / 2.0
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
            
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / float(h)
        
        # Traffic signs are generally square-ish / circular / triangular (aspect ratio 0.65 - 1.5)
        if 0.60 <= aspect <= 1.65:
            # Score candidate by area and proximity to image center
            box_cx = x + w / 2.0
            box_cy = y + h / 2.0
            dist_to_center = np.sqrt((box_cx - center_x) ** 2 + (box_cy - center_y) ** 2)
            max_dist = np.sqrt(center_x ** 2 + center_y ** 2)
            center_score = 1.0 - (dist_to_center / (max_dist + 1e-6))
            
            # Color density in box
            box_mask = cleaned_mask[y:y+h, x:x+w]
            density = np.sum(box_mask > 0) / float(w * h)
            
            score = (area / float(H * W)) * 0.5 + center_score * 0.3 + density * 0.2
            candidate_boxes.append((score, (x, y, w, h)))
            
    best_box = None
    detection_method = "none"
    
    if candidate_boxes:
        candidate_boxes.sort(key=lambda item: item[0], reverse=True)
        best_box = candidate_boxes[0][1]
        detection_method = "color_geometry_contour"
    else:
        # Check center reticle region
        min_dim = min(H, W)
        crop_sz = int(min_dim * reticle_crop_ratio)
        rx = max(0, int((W - crop_sz) / 2))
        ry = max(0, int((H - crop_sz) / 2))
        rw = min(W - rx, crop_sz)
        rh = min(H - ry, crop_sz)
        
        center_patch = bgr_image[ry:ry+rh, rx:rx+rw]
        gray_center = cv2.cvtColor(center_patch, cv2.COLOR_BGR2GRAY)
        
        # Check if the center patch contains sufficient edge texture / contrast
        laplacian_var = float(cv2.Laplacian(gray_center, cv2.CV_64F).var())
        contrast_std = float(np.std(gray_center))
        edges = cv2.Canny(gray_center, 50, 150)
        edge_density = float(np.sum(edges > 0) / (rw * rh))
        
        # If the center patch has actual structure (not empty flat background)
        if laplacian_var > 35.0 and contrast_std > 20.0 and edge_density > 0.02:
            best_box = (rx, ry, rw, rh)
            detection_method = "reticle_centered_prior"
        else:
            # Entire scene is low texture background (wall/desk/ceiling) with no sign
            return {
                "sign_detected": False,
                "detection_method": "none",
                "bounding_box": None,
                "cropped_bgr": bgr_image,
                "warning": "No traffic sign detected in camera view. Position sign within the center reticle.",
                "quality": {
                    "laplacian_var": round(laplacian_var, 1),
                    "contrast_std": round(contrast_std, 1),
                    "edge_density": round(edge_density, 3)
                }
            }
            
    # Add a 10% padding margin around the detected sign bounding box
    x, y, w, h = best_box
    pad_x = int(w * 0.10)
    pad_y = int(h * 0.10)
    
    crop_x1 = max(0, x - pad_x)
    crop_y1 = max(0, y - pad_y)
    crop_x2 = min(W, x + w + pad_x)
    crop_y2 = min(H, y + h + pad_y)
    
    cropped_bgr = bgr_image[crop_y1:crop_y2, crop_x1:crop_x2]
    
    # Assess optical quality on the cropped sign ROI
    gray_roi = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2GRAY)
    roi_blur_var = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())
    roi_brightness = float(np.mean(gray_roi))
    roi_contrast = float(np.std(gray_roi))
    
    warning = None
    if roi_blur_var < 30.0:
        warning = "Camera view is too blurry for reliable recognition."
    elif roi_brightness < 35.0:
        warning = "Lighting is too dark for clear sign identification."
    elif roi_brightness > 230.0:
        warning = "Excessive glare / overexposure on traffic sign."
    elif min(cropped_bgr.shape[:2]) < 28:
        warning = "Traffic sign is too distant / small in camera frame."
        
    return {
        "sign_detected": True,
        "detection_method": detection_method,
        "bounding_box": {
            "x": int(crop_x1),
            "y": int(crop_y1),
            "w": int(crop_x2 - crop_x1),
            "h": int(crop_y2 - crop_y1),
            "frame_width": W,
            "frame_height": H
        },
        "cropped_bgr": cropped_bgr,
        "warning": warning,
        "quality": {
            "laplacian_var": round(roi_blur_var, 1),
            "brightness": round(roi_brightness, 1),
            "contrast": round(roi_contrast, 1),
            "roi_size": [int(cropped_bgr.shape[1]), int(cropped_bgr.shape[0])]
        }
    }


def _assess_roi_quality(cropped_bgr: np.ndarray) -> tuple:
    """
    Shared helper: assess optical quality of a cropped ROI.
    Returns (warning, quality_dict).
    """
    gray_roi = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2GRAY)
    roi_blur_var = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())
    roi_brightness = float(np.mean(gray_roi))
    roi_contrast = float(np.std(gray_roi))

    warning = None
    if roi_blur_var < 30.0:
        warning = "Camera view is too blurry for reliable recognition."
    elif roi_brightness < 35.0:
        warning = "Lighting is too dark for clear sign identification."
    elif roi_brightness > 230.0:
        warning = "Excessive glare / overexposure on traffic sign."
    elif min(cropped_bgr.shape[:2]) < 28:
        warning = "Traffic sign is too distant / small in camera frame."

    quality = {
        "laplacian_var": round(roi_blur_var, 1),
        "brightness": round(roi_brightness, 1),
        "contrast": round(roi_contrast, 1),
        "roi_size": [int(cropped_bgr.shape[1]), int(cropped_bgr.shape[0])]
    }
    return warning, quality


def detect_all_traffic_sign_rois(
    bgr_image: np.ndarray,
    reticle_crop_ratio: float = 0.65,
    max_detections: int = 5
) -> Dict[str, Any]:
    """
    Detects ALL valid traffic sign candidates in a frame and returns them sorted
    by score (highest first). Uses the same HSV color segmentation logic as
    `detect_traffic_sign_roi` but collects every qualifying contour instead of
    just the best one.

    Returns a dict with:
      - signs_detected (int)
      - detections (list of per-sign dicts, each matching the single-detect format
        plus a `score` field)
      - frame_quality (dict with laplacian_var, contrast_std, edge_density)

    Falls back to the reticle-prior single-sign approach when no colour contours
    are found, wrapping the result as a one-element list.
    Caps results at `max_detections` (default 5).
    """
    H, W, _ = bgr_image.shape
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)

    # Compute whole-frame quality metrics once
    gray_full = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    frame_lap_var = float(cv2.Laplacian(gray_full, cv2.CV_64F).var())
    frame_contrast_std = float(np.std(gray_full))
    frame_edges = cv2.Canny(gray_full, 50, 150)
    frame_edge_density = float(np.sum(frame_edges > 0) / (H * W))
    frame_quality = {
        "laplacian_var": round(frame_lap_var, 1),
        "contrast_std": round(frame_contrast_std, 1),
        "edge_density": round(frame_edge_density, 4)
    }

    # --- Colour masks (identical to detect_traffic_sign_roi) ---
    lower_red1 = np.array([0, 60, 50])
    upper_red1 = np.array([12, 255, 255])
    lower_red2 = np.array([168, 60, 50])
    upper_red2 = np.array([180, 255, 255])
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)

    lower_blue = np.array([95, 60, 45])
    upper_blue = np.array([135, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

    lower_yellow = np.array([15, 65, 65])
    upper_yellow = np.array([36, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

    combined_mask = cv2.bitwise_or(mask_red, cv2.bitwise_or(mask_blue, mask_yellow))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = max(400, int((H * W) * 0.003))
    max_area = int((H * W) * 0.85)
    center_x, center_y = W / 2.0, H / 2.0

    candidate_boxes: List[tuple] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / float(h)
        if 0.60 <= aspect <= 1.65:
            box_cx = x + w / 2.0
            box_cy = y + h / 2.0
            dist_to_center = np.sqrt((box_cx - center_x) ** 2 + (box_cy - center_y) ** 2)
            max_dist = np.sqrt(center_x ** 2 + center_y ** 2)
            center_score = 1.0 - (dist_to_center / (max_dist + 1e-6))
            box_mask = cleaned_mask[y:y+h, x:x+w]
            density = np.sum(box_mask > 0) / float(w * h)
            score = (area / float(H * W)) * 0.5 + center_score * 0.3 + density * 0.2
            candidate_boxes.append((score, (x, y, w, h)))

    if not candidate_boxes:
        # Fall back to reticle-prior (single detection) wrapped as one-element list
        min_dim = min(H, W)
        crop_sz = int(min_dim * reticle_crop_ratio)
        rx = max(0, int((W - crop_sz) / 2))
        ry = max(0, int((H - crop_sz) / 2))
        rw = min(W - rx, crop_sz)
        rh = min(H - ry, crop_sz)

        center_patch = bgr_image[ry:ry+rh, rx:rx+rw]
        gray_center = cv2.cvtColor(center_patch, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray_center, cv2.CV_64F).var())
        con_std = float(np.std(gray_center))
        edges_c = cv2.Canny(gray_center, 50, 150)
        edge_den = float(np.sum(edges_c > 0) / (rw * rh))

        if lap_var > 35.0 and con_std > 20.0 and edge_den > 0.02:
            # Pad the reticle box
            x, y, w, h = rx, ry, rw, rh
            pad_x = int(w * 0.10)
            pad_y = int(h * 0.10)
            cx1 = max(0, x - pad_x)
            cy1 = max(0, y - pad_y)
            cx2 = min(W, x + w + pad_x)
            cy2 = min(H, y + h + pad_y)
            cropped_bgr = bgr_image[cy1:cy2, cx1:cx2]
            warning, quality = _assess_roi_quality(cropped_bgr)
            det = {
                "sign_detected": True,
                "detection_method": "reticle_centered_prior",
                "bounding_box": {
                    "x": int(cx1), "y": int(cy1),
                    "w": int(cx2 - cx1), "h": int(cy2 - cy1),
                    "frame_width": W, "frame_height": H
                },
                "cropped_bgr": cropped_bgr,
                "score": 0.0,
                "warning": warning,
                "quality": quality
            }
            return {
                "signs_detected": 1,
                "detections": [det],
                "frame_quality": frame_quality
            }
        else:
            # Truly no sign
            return {
                "signs_detected": 0,
                "detections": [],
                "frame_quality": frame_quality
            }

    # Sort all colour-contour candidates by score, cap at max_detections
    candidate_boxes.sort(key=lambda item: item[0], reverse=True)
    candidate_boxes = candidate_boxes[:max_detections]

    detections = []
    for score, (x, y, w, h) in candidate_boxes:
        pad_x = int(w * 0.10)
        pad_y = int(h * 0.10)
        cx1 = max(0, x - pad_x)
        cy1 = max(0, y - pad_y)
        cx2 = min(W, x + w + pad_x)
        cy2 = min(H, y + h + pad_y)
        cropped_bgr = bgr_image[cy1:cy2, cx1:cx2]
        warning, quality = _assess_roi_quality(cropped_bgr)
        detections.append({
            "sign_detected": True,
            "detection_method": "color_geometry_contour",
            "bounding_box": {
                "x": int(cx1), "y": int(cy1),
                "w": int(cx2 - cx1), "h": int(cy2 - cy1),
                "frame_width": W, "frame_height": H
            },
            "cropped_bgr": cropped_bgr,
            "score": round(float(score), 4),
            "warning": warning,
            "quality": quality
        })

    return {
        "signs_detected": len(detections),
        "detections": detections,
        "frame_quality": frame_quality
    }
