"""
Traffic Sign Validation and Multi-Sign Detection Module.

Enforces strict traffic-sign-only detection:
1. Discards non-traffic-sign objects (person, animal, car, building, food, scenery).
2. Rejects false classifications without forcing inputs into 43 GTSRB classes.
3. Recognizes multiple traffic signs in a single frame separately.
4. Identifies blurry, unclear, or partially visible signs with an uncertainty warning.
"""

import cv2
import numpy as np
import torch
from PIL import Image
from typing import Dict, Any, List, Optional, Tuple

from ml.constants import GTSRB_CLASSES, CLASS_CATEGORIES
from ml.model import TrafficSignCNN, get_inference_transform, compute_uncertainty_metrics
from ml.detector import detect_all_traffic_sign_rois, _assess_roi_quality
from ml.enhancement import assess_image_quality


def compute_sign_color_metrics(bgr: np.ndarray) -> Dict[str, float]:
    """
    Computes presence of standardized GTSRB sign pigments in HSV space:
    - Red: Prohibitory rings, Warning triangles, Stop octagons
    - Blue: Mandatory circles, Information rectangles
    - Yellow: Priority road diamonds, Warning sign centers
    """
    H, W = bgr.shape[:2]
    total_pixels = float(H * W)
    if total_pixels == 0:
        return {"color_ratio": 0.0, "red_ratio": 0.0, "blue_ratio": 0.0, "yellow_ratio": 0.0}

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Red wraps around 0 and 180 in OpenCV HSV
    mask_r1 = cv2.inRange(hsv, np.array([0, 50, 40]), np.array([12, 255, 255]))
    mask_r2 = cv2.inRange(hsv, np.array([168, 50, 40]), np.array([180, 255, 255]))
    mask_r = cv2.bitwise_or(mask_r1, mask_r2)

    # Blue
    mask_b = cv2.inRange(hsv, np.array([95, 50, 40]), np.array([135, 255, 255]))

    # Yellow
    mask_y = cv2.inRange(hsv, np.array([15, 60, 50]), np.array([36, 255, 255]))

    combined = cv2.bitwise_or(mask_r, cv2.bitwise_or(mask_b, mask_y))

    return {
        "color_ratio": round(float(np.sum(combined > 0)) / total_pixels, 4),
        "red_ratio": round(float(np.sum(mask_r > 0)) / total_pixels, 4),
        "blue_ratio": round(float(np.sum(mask_b > 0)) / total_pixels, 4),
        "yellow_ratio": round(float(np.sum(mask_y > 0)) / total_pixels, 4),
    }


def compute_embedding_cosine_similarity(
    feature_vec: np.ndarray,
    reference_features: Optional[np.ndarray]
) -> float:
    """
    Computes maximum cosine similarity of input feature embedding
    against the reference GTSRB traffic sign manifold.
    """
    if reference_features is None or len(reference_features) == 0:
        return 0.90 # Default fallback if references not loaded

    feat_norm = np.linalg.norm(feature_vec) + 1e-8
    ref_norms = np.linalg.norm(reference_features, axis=1) + 1e-8
    dot_products = np.dot(reference_features, feature_vec)
    cos_sims = dot_products / (ref_norms * feat_norm)
    return float(np.max(cos_sims))


def validate_and_classify_patch(
    bgr_patch: np.ndarray,
    model: TrafficSignCNN,
    reference_features: Optional[np.ndarray],
    device: torch.device = torch.device("cpu")
) -> Dict[str, Any]:
    """
    Strictly validates whether a cropped image patch is a genuine traffic sign.
    Returns validation status, uncertainty diagnostics, and classification results.
    """
    H, W = bgr_patch.shape[:2]
    if H < 16 or W < 16:
        return {
            "is_valid": False,
            "status": "NOT_A_TRAFFIC_SIGN",
            "message": "It's not a traffic sign."
        }

    # 1. Optical Quality & Color Analysis
    quality = assess_image_quality(bgr_patch)
    color_metrics = compute_sign_color_metrics(bgr_patch)
    color_ratio = color_metrics["color_ratio"]

    # 2. CNN Forward Pass & Latent Representation Extraction
    transform = get_inference_transform()
    rgb = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    x = transform(pil_img).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits, features = model(x, return_features=True)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        feat_vec = features.cpu().numpy()[0]

    pred_class_id = int(np.argmax(probs))
    confidence = float(probs[pred_class_id])
    entropy, margin = compute_uncertainty_metrics(probs)

    # 3. Manifold Embedding Distance
    cos_sim = compute_embedding_cosine_similarity(feat_vec, reference_features)

    # 4. Uncertainty & Blur Check (Requirement 7)
    # If the image possesses sign color and reasonable embedding proximity,
    # but optical quality is degraded (blur, low contrast, partial visibility)
    is_blurry = quality["insufficient_for_recognition"] or quality["readability_score"] < 40.0
    if cos_sim >= 0.81 and color_ratio >= 0.03 and is_blurry:
        return {
            "is_valid": True,
            "is_uncertain": True,
            "status": "UNCERTAIN_SIGN",
            "message": "Traffic sign detected, but image is blurry, unclear or partially visible.",
            "predicted_class_id": pred_class_id,
            "predicted_class_name": GTSRB_CLASSES.get(pred_class_id, f"Class {pred_class_id}"),
            "category": CLASS_CATEGORIES.get(pred_class_id, "General"),
            "confidence": round(confidence, 4),
            "confidence_percentage": round(confidence * 100, 2),
            "entropy": entropy,
            "margin": margin,
            "cosine_similarity": round(cos_sim, 4),
            "quality": quality,
            "color_metrics": color_metrics
        }

    # 5. Strict Traffic Sign Acceptance Gate
    # - Must have high embedding cosine similarity (>= 0.825)
    # - Must have traffic sign color pigments (>= 0.025)
    # - Must have confident Softmax prediction (>= 0.50)
    # - Must not be noise/flat background
    if cos_sim >= 0.825 and color_ratio >= 0.025 and confidence >= 0.50:
        uncertainty_msg = None
        if confidence < 0.65 or entropy > 1.80 or margin < 0.25:
            uncertainty_msg = "Traffic sign detected, but recognition is uncertain."

        return {
            "is_valid": True,
            "is_uncertain": uncertainty_msg is not None,
            "status": "VALID_SIGN",
            "message": uncertainty_msg or "Valid traffic sign detected.",
            "predicted_class_id": pred_class_id,
            "predicted_class_name": GTSRB_CLASSES.get(pred_class_id, f"Class {pred_class_id}"),
            "category": CLASS_CATEGORIES.get(pred_class_id, "General"),
            "confidence": round(confidence, 4),
            "confidence_percentage": round(confidence * 100, 2),
            "entropy": entropy,
            "margin": margin,
            "cosine_similarity": round(cos_sim, 4),
            "quality": quality,
            "color_metrics": color_metrics
        }

    # 6. Rejection: Non-Traffic-Sign Object (Requirement 2 & 6)
    return {
        "is_valid": False,
        "is_uncertain": False,
        "status": "NOT_A_TRAFFIC_SIGN",
        "message": "It's not a traffic sign.",
        "predicted_class_id": None,
        "confidence": None,
        "cosine_similarity": round(cos_sim, 4),
        "quality": quality,
        "color_metrics": color_metrics
    }


def detect_and_validate_all_signs(
    bgr_image: np.ndarray,
    model: TrafficSignCNN,
    reference_features: Optional[np.ndarray],
    device: torch.device = torch.device("cpu"),
    max_detections: int = 5
) -> Dict[str, Any]:
    """
    Main detection & validation pipeline for image uploads and live camera frames.
    
    1. Runs multi-sign candidate localization.
    2. Strictly validates each candidate ROI.
    3. If multiple signs are detected, recognizes each separately.
    4. If no valid sign is detected anywhere in the image, displays:
       "It's not a traffic sign." and displays NO prediction or confidence score.
    5. If a sign is detected but blurry, returns an uncertainty warning.
    """
    H, W = bgr_image.shape[:2]

    # Step 1: Detect candidate ROIs in the scene
    detection_bundle = detect_all_traffic_sign_rois(bgr_image, max_detections=max_detections)
    candidates = detection_bundle.get("detections", [])

    valid_detections = []
    uncertain_detections = []

    # Step 2: Validate each localized candidate
    for cand in candidates:
        crop_bgr = cand.get("cropped_bgr")
        if crop_bgr is None or crop_bgr.shape[0] < 16 or crop_bgr.shape[1] < 16:
            continue

        val = validate_and_classify_patch(crop_bgr, model, reference_features, device)
        if val["is_valid"]:
            box = cand.get("bounding_box", {
                "x": 0, "y": 0, "w": crop_bgr.shape[1], "h": crop_bgr.shape[0],
                "frame_width": W, "frame_height": H
            })
            entry = {
                "bounding_box": box,
                "predicted_class_id": val["predicted_class_id"],
                "predicted_class_name": val["predicted_class_name"],
                "category": val["category"],
                "confidence": val["confidence"],
                "confidence_percentage": val["confidence_percentage"],
                "entropy": val.get("entropy", 0.0),
                "margin": val.get("margin", 0.0),
                "is_uncertain": val.get("is_uncertain", False),
                "readability_warning": val.get("message") if val.get("is_uncertain") else None,
                "cropped_bgr": crop_bgr,
                "detection_method": cand.get("detection_method", "color_geometry_contour"),
                "status": val["status"]
            }
            if val["status"] == "UNCERTAIN_SIGN":
                uncertain_detections.append(entry)
            else:
                valid_detections.append(entry)

    # Step 3: What if no candidate contours were segmented?
    # Test if the entire uploaded image is a tightly-cropped sign!
    if not valid_detections and not uncertain_detections:
        full_val = validate_and_classify_patch(bgr_image, model, reference_features, device)
        if full_val["is_valid"]:
            entry = {
                "bounding_box": {"x": 0, "y": 0, "w": W, "h": H, "frame_width": W, "frame_height": H},
                "predicted_class_id": full_val["predicted_class_id"],
                "predicted_class_name": full_val["predicted_class_name"],
                "category": full_val["category"],
                "confidence": full_val["confidence"],
                "confidence_percentage": full_val["confidence_percentage"],
                "entropy": full_val.get("entropy", 0.0),
                "margin": full_val.get("margin", 0.0),
                "is_uncertain": full_val.get("is_uncertain", False),
                "readability_warning": full_val.get("message") if full_val.get("is_uncertain") else None,
                "cropped_bgr": bgr_image,
                "detection_method": "full_image_eval",
                "status": full_val["status"]
            }
            if full_val["status"] == "UNCERTAIN_SIGN":
                uncertain_detections.append(entry)
            else:
                valid_detections.append(entry)

    # Combine detections: prioritize clear valid signs over uncertain ones
    final_detections = valid_detections + uncertain_detections

    # Step 4: Handle outcomes
    if not final_detections:
        # NON-TRAFFIC SIGN OBJECT: Person, animal, car, building, food, scenery, etc.
        return {
            "is_traffic_sign": False,
            "sign_detected": False,
            "signs_detected_count": 0,
            "status": "NOT_A_TRAFFIC_SIGN",
            "message": "It's not a traffic sign.",
            "predicted_class_id": None,
            "predicted_class_name": None,
            "confidence": None,
            "confidence_percentage": None,
            "detections": []
        }

    # VALID TRAFFIC SIGN(S) DETECTED
    primary = final_detections[0]
    return {
        "is_traffic_sign": True,
        "sign_detected": True,
        "signs_detected_count": len(final_detections),
        "status": primary["status"],
        "message": primary.get("readability_warning") or "Traffic sign recognized successfully.",
        "predicted_class_id": primary["predicted_class_id"],
        "predicted_class_name": primary["predicted_class_name"],
        "category": primary["category"],
        "confidence": primary["confidence"],
        "confidence_percentage": primary["confidence_percentage"],
        "entropy": primary.get("entropy", 0.0),
        "margin": primary.get("margin", 0.0),
        "readability_warning": primary.get("readability_warning"),
        "detections": final_detections
    }
