"""
TrafficSignCNN PyTorch Model Architecture
Includes:
- Feature extraction layer (penultimate 128-d embeddings for drift analysis)
- 43-class GTSRB classifier
- Uncertainty metrics: Shannon entropy, top-1/top-2 margin, top-5 distribution
"""

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from typing import Dict, Any, Tuple, List, Optional
import numpy as np

from ml.constants import NUM_CLASSES, GTSRB_CLASSES, CLASS_CATEGORIES, IMAGE_SIZE, EMBEDDING_DIM

class TrafficSignCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, embedding_dim: int = EMBEDDING_DIM):
        super(TrafficSignCNN, self).__init__()
        
        # Block 1: 48x48 -> 24x24
        self.conv1_1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1_1 = nn.BatchNorm2d(32)
        self.conv1_2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn1_2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.drop1 = nn.Dropout(0.2)
        
        # Block 2: 24x24 -> 12x12
        self.conv2_1 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2_1 = nn.BatchNorm2d(64)
        self.conv2_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn2_2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.drop2 = nn.Dropout(0.25)
        
        # Block 3: 12x12 -> 6x6
        self.conv3_1 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3_1 = nn.BatchNorm2d(128)
        self.conv3_2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn3_2 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.drop3 = nn.Dropout(0.3)
        
        # Dense feature projection: 128 * 6 * 6 = 4608 -> 256
        self.fc1 = nn.Linear(128 * 6 * 6, 256)
        self.bn_fc1 = nn.BatchNorm1d(256)
        self.drop_fc1 = nn.Dropout(0.4)
        
        # Feature representation layer (used for statistical drift detection KS/MMD)
        self.feature_layer = nn.Linear(256, embedding_dim)
        self.bn_feature = nn.BatchNorm1d(embedding_dim)
        
        # Final classification head
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract intermediate 128-dimensional representation embeddings."""
        x = F.relu(self.bn1_1(self.conv1_1(x)))
        x = F.relu(self.bn1_2(self.conv1_2(x)))
        x = self.drop1(self.pool1(x))
        
        x = F.relu(self.bn2_1(self.conv2_1(x)))
        x = F.relu(self.bn2_2(self.conv2_2(x)))
        x = self.drop2(self.pool2(x))
        
        x = F.relu(self.bn3_1(self.conv3_1(x)))
        x = F.relu(self.bn3_2(self.conv3_2(x)))
        x = self.drop3(self.pool3(x))
        
        x = torch.flatten(x, 1)
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.drop_fc1(x)
        
        features = F.relu(self.bn_feature(self.feature_layer(x)))
        return features

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.extract_features(x)
        logits = self.classifier(features)
        if return_features:
            return logits, features
        return logits

def get_inference_transform():
    """Standard inference preprocessing for GTSRB traffic sign images."""
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.3337, 0.3064, 0.3171], std=[0.2672, 0.2564, 0.2629])
    ])

def get_train_transform():
    """Data augmentation transforms for training and adaptation fine-tuning."""
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.RandomRotation(15),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.3337, 0.3064, 0.3171], std=[0.2672, 0.2564, 0.2629])
    ])

def compute_uncertainty_metrics(probs: np.ndarray) -> Tuple[float, float]:
    """
    Computes:
    - Shannon Entropy in bits: H = -sum(p * log2(p + eps))
    - Prediction Margin: p_top1 - p_top2
    """
    eps = 1e-12
    probs_safe = np.clip(probs, eps, 1.0)
    entropy = float(-np.sum(probs_safe * np.log2(probs_safe)))
    
    sorted_probs = np.sort(probs)[::-1]
    top1 = float(sorted_probs[0])
    top2 = float(sorted_probs[1]) if len(sorted_probs) > 1 else 0.0
    margin = float(top1 - top2)
    return round(entropy, 4), round(margin, 4)

def run_model_inference(
    model: TrafficSignCNN,
    image_pil: Image.Image,
    device: torch.device = torch.device("cpu")
) -> Dict[str, Any]:
    """
    Executes single image forward pass and extracts:
    - Class prediction
    - Top 5 classes with probabilities
    - Full 43-class probability distribution
    - Shannon entropy & prediction margin
    - 128-d latent feature vector
    """
    model.eval()
    transform = get_inference_transform()
    tensor_img = transform(image_pil).unsqueeze(0).to(device)
    
    with torch.no_grad():
        logits, features = model(tensor_img, return_features=True)
        probs_tensor = F.softmax(logits, dim=1)
        probs = probs_tensor.cpu().numpy()[0]
        feature_vec = features.cpu().numpy()[0].tolist()

    pred_class_id = int(np.argmax(probs))
    confidence = float(probs[pred_class_id])
    entropy, margin = compute_uncertainty_metrics(probs)

    # Top-5 rankings
    top5_indices = np.argsort(probs)[::-1][:5]
    top5 = [
        {
            "class_id": int(idx),
            "class_name": GTSRB_CLASSES.get(int(idx), f"Class {idx}"),
            "category": CLASS_CATEGORIES.get(int(idx), "General"),
            "probability": round(float(probs[idx]), 4),
            "percentage": round(float(probs[idx]) * 100, 2)
        }
        for idx in top5_indices
    ]

    all_probabilities = [
        {
            "class_id": i,
            "class_name": GTSRB_CLASSES.get(i, f"Class {i}"),
            "probability": round(float(p), 4)
        }
        for i, p in enumerate(probs)
    ]

    return {
        "predicted_class_id": pred_class_id,
        "predicted_class_name": GTSRB_CLASSES.get(pred_class_id, f"Class {pred_class_id}"),
        "category": CLASS_CATEGORIES.get(pred_class_id, "General"),
        "confidence": round(confidence, 4),
        "confidence_percentage": round(confidence * 100, 2),
        "entropy": entropy,
        "margin": margin,
        "top5": top5,
        "all_probabilities": all_probabilities,
        "features": feature_vec
    }
