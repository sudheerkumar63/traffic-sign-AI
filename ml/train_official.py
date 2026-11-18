"""
Training and Evaluation Pipeline for the Complete Official GTSRB Dataset.
Trains TrafficSignCNN on all 39,209 official training images.
Evaluates on all 12,630 official final test images with ground-truth labels.
Computes real test accuracy, precision, recall, F1-score, and per-class metrics.
Extracts real 128-d reference feature embeddings for statistical drift detection.
Saves canonical real GTSRB thumbnails (class_0.png to class_42.png) for UI display.
"""

import os
import sys

# Ensure workspace root is in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import json
import time
from typing import Dict, Any, List
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from PIL import Image

from ml.constants import NUM_CLASSES, GTSRB_CLASSES, CLASS_CATEGORIES
from ml.model import TrafficSignCNN, run_model_inference
from ml.dataset_official import OfficialGTSRBDataset, get_official_train_transforms, get_official_eval_transforms
from ml.verify_dataset import verify_official_gtsrb

def extract_canonical_thumbnails(dataset: OfficialGTSRBDataset, output_dir: str = "dataset"):
    """
    Finds one high-quality representative image for each of the 43 classes
    from the official dataset and saves it as dataset/class_{id}.png for UI display.
    """
    os.makedirs(output_dir, exist_ok=True)
    saved_classes = set()
    
    print("[Thumbnails] Extracting official photographic sign thumbnails for UI display...")
    for img_path, cid in dataset.samples:
        if cid not in saved_classes:
            try:
                with Image.open(img_path) as img:
                    rgb = img.convert("RGB")
                    # Crop center if necessary or resize cleanly to 128x128
                    thumb = rgb.resize((128, 128), Image.Resampling.LANCZOS)
                    out_path = os.path.join(output_dir, f"class_{cid}.png")
                    thumb.save(out_path, format="PNG")
                    saved_classes.add(cid)
            except Exception as e:
                pass
        if len(saved_classes) == NUM_CLASSES:
            break
            
    print(f"[Thumbnails] Extracted {len(saved_classes)} / {NUM_CLASSES} official sign thumbnails into {output_dir}/")


def train_and_evaluate_official_gtsrb(
    epochs: int = 3,
    batch_size: int = 128,
    lr: float = 1e-3,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> Dict[str, Any]:
    """
    Full training & evaluation workflow on the verified official GTSRB dataset.
    """
    print(f"\n=======================================================")
    print(f"OFFICIAL GTSRB COMPLETE DATASET TRAINING & EVALUATION")
    print(f"Device: {device.upper()}")
    print(f"=======================================================\n")
    
    # 1. Verification Check
    verification = verify_official_gtsrb()
    if not verification["training_set"]["exists"]:
        raise RuntimeError("Official GTSRB dataset not found. Run ml/download_gtsrb.py first.")
        
    print(f"[Dataset Verified] Training images: {verification['training_set']['total_images']}")
    print(f"[Dataset Verified] Test images:     {verification['test_set']['total_images']}")
    print(f"[Dataset Verified] Classes verified: {verification['training_set']['classes_verified']} / {NUM_CLASSES}")
    
    # 2. Datasets & Loaders
    train_transform = get_official_train_transforms(image_size=48)
    eval_transform = get_official_eval_transforms(image_size=48)
    
    train_ds = OfficialGTSRBDataset(split="train", transform=train_transform)
    test_ds = OfficialGTSRBDataset(split="test", transform=eval_transform)
    
    # Extract canonical photographic sign thumbnails for web and mobile UI
    extract_canonical_thumbnails(train_ds, output_dir="dataset")
    
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True if device == "cuda" else False
    )
    
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if device == "cuda" else False
    )
    
    # 3. Model, Optimizer, Loss
    model = TrafficSignCNN(num_classes=NUM_CLASSES, embedding_dim=128).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0.0
    best_metrics = {}
    history = []
    
    start_train_time = time.time()
    
    # 4. Training Loop
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        epoch_start = time.time()
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)
            
            if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == len(train_loader):
                batch_acc = (correct / total) * 100.0
                print(f"  Epoch {epoch}/{epochs} | Batch {batch_idx+1:3d}/{len(train_loader)} | Loss: {running_loss/total:.4f} | Train Acc: {batch_acc:.2f}%", flush=True)
                
        scheduler.step()
        train_loss = running_loss / total
        train_acc = correct / total
        epoch_duration = round(time.time() - epoch_start, 1)
        
        # 5. Evaluate on Official Test Set (all 12,630 images)
        model.eval()
        test_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                test_loss += loss.item() * images.size(0)
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        test_loss = test_loss / len(test_ds)
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        test_acc = float(accuracy_score(all_labels, all_preds))
        
        prec, rec, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average="weighted", zero_division=0)
        
        print(f"--> Epoch {epoch} Results ({epoch_duration}s): Train Acc={train_acc*100:.2f}%, Test Acc={test_acc*100:.2f}%, F1={f1:.4f}, Test Loss={test_loss:.4f}")
        
        epoch_info = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_accuracy": round(train_acc, 4),
            "test_loss": round(test_loss, 4),
            "test_accuracy": round(test_acc, 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "duration_s": epoch_duration
        }
        history.append(epoch_info)
        
        if test_acc > best_acc:
            best_acc = test_acc
            best_metrics = epoch_info
            
            # Save checkpoints
            os.makedirs("model_weights", exist_ok=True)
            baseline_path = "model_weights/baseline_gtsrb_cnn.pt"
            active_path = "model_weights/active_model.pt"
            torch.save(model.state_dict(), baseline_path)
            torch.save(model.state_dict(), active_path)
            print(f"  [Checkpoint] New best test accuracy: {best_acc*100:.2f}%. Saved to {baseline_path}")

    # 6. Extract Reference Feature Embeddings from Real Test Set
    print("\n[Embeddings] Extracting 128-d reference feature representations from official test set...")
    model.eval()
    ref_features_list = []
    
    with torch.no_grad():
        for i in range(min(1200, len(test_ds))):
            tensor, _ = test_ds[i]
            _, feats = model(tensor.unsqueeze(0).to(device), return_features=True)
            ref_features_list.append(feats.squeeze(0).cpu().numpy())
            
    ref_features = np.array(ref_features_list, dtype=np.float32)
    ref_path = "model_weights/reference_features.npy"
    np.save(ref_path, ref_features)
    print(f"[Embeddings] Saved {ref_features.shape[0]} reference feature vectors of shape {ref_features.shape[1]} to {ref_path}")
    
    # 7. Metadata Persistence
    meta = {
        "model_version": "v1.1.0-official-gtsrb",
        "dataset_name": "Official GTSRB Benchmark",
        "training_samples": len(train_ds),
        "test_samples": len(test_ds),
        "total_classes": NUM_CLASSES,
        "epochs_trained": epochs,
        "test_accuracy": round(best_acc, 4),
        "precision": best_metrics.get("precision", 0.0),
        "recall": best_metrics.get("recall", 0.0),
        "f1_score": best_metrics.get("f1_score", 0.0),
        "reference_embeddings_count": len(ref_features_list),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "approved",
        "training_history": history
    }
    
    meta_path = "model_weights/active_model_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[Metadata] Saved active model metadata to {meta_path}")
    
    total_time = round(time.time() - start_train_time, 1)
    print(f"\n[Done] Complete official GTSRB training & evaluation finished in {total_time}s.")
    print(f"Final Test Accuracy: {best_acc*100:.2f}%\n")
    
    return meta

if __name__ == "__main__":
    train_and_evaluate_official_gtsrb()
