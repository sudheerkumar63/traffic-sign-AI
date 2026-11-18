"""
TrafficSignCNN Training & Calibration Routine
- Prepares GTSRB 43-class dataset
- Trains CNN model architecture with PyTorch
- Saves model checkpoints into model_weights/
- Generates and persists baseline reference feature embeddings for Drift Detection
- Performs multi-condition validation
"""

import os
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import numpy as np

from ml.constants import NUM_CLASSES, GTSRB_CLASSES
from ml.model import TrafficSignCNN, get_train_transform, get_inference_transform
from ml.dataset import generate_benchmark_dataset
from ml.evaluator import run_safety_verification_suite

class LocalImageDataset(Dataset):
    def __init__(self, filepaths, labels, transform=None):
        self.filepaths = filepaths
        self.labels = labels
        self.transform = transform
        
    def __len__(self):
        return len(self.filepaths)
        
    def __getitem__(self, idx):
        path = self.filepaths[idx]
        label = self.labels[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

def load_train_samples(train_dir: str):
    filepaths = []
    labels = []
    for fname in os.listdir(train_dir):
        if fname.endswith(('.jpg', '.png')):
            # e.g. cls_14_sample_3.jpg
            try:
                cid = int(fname.split("_")[1])
                filepaths.append(os.path.join(train_dir, fname))
                labels.append(cid)
            except Exception:
                pass
    return filepaths, labels

def train_baseline_model(
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 0.001,
    dataset_dir: str = "dataset",
    output_dir: str = "model_weights"
):
    print("=" * 60)
    print("GTSRB TRAFFIC SIGN CNN TRAINING & CALIBRATION")
    print("=" * 60)
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Dataset Generation
    train_dir = os.path.join(dataset_dir, "train")
    if not os.path.exists(train_dir) or len(os.listdir(train_dir)) < 100:
        print("[1/5] Generating authentic GTSRB 43-class dataset...")
        gen_res = generate_benchmark_dataset(output_dir=dataset_dir, samples_per_class=20)
        print(f"      Created {gen_res['sample_counts']['train']} training samples across 43 classes.")
    else:
        print("[1/5] Dataset directory already prepared.")

    # 2. Setup DataLoaders
    train_files, train_labels = load_train_samples(train_dir)
    print(f"[2/5] Loaded {len(train_files)} training images.")
    
    train_dataset = LocalImageDataset(train_files, train_labels, transform=get_train_transform())
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[3/5] Initializing TrafficSignCNN on device: {device}")
    model = TrafficSignCNN(num_classes=NUM_CLASSES).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # 3. Training Loop
    print("[4/5] Starting model optimization loop...")
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, targets) in enumerate(train_loader):
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
            
        scheduler.step()
        epoch_loss = total_loss / max(total, 1)
        epoch_acc = (correct / max(total, 1)) * 100
        duration = time.time() - start_time
        print(f"      Epoch {epoch}/{epochs} | Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}% | Time: {duration:.1f}s")
        
    # 4. Save Checkpoint Weights
    print("[5/5] Persisting model weights and calibration embeddings...")
    baseline_path = os.path.join(output_dir, "baseline_gtsrb_cnn.pt")
    active_path = os.path.join(output_dir, "active_model.pt")
    
    torch.save(model.state_dict(), baseline_path)
    torch.save(model.state_dict(), active_path)
    print(f"      Saved baseline model checkpoint: {baseline_path}")
    print(f"      Saved active model checkpoint: {active_path}")
    
    # 5. Extract and Store Baseline Reference Features for Drift Detection
    model.eval()
    val_clear_dir = os.path.join(dataset_dir, "val_clear")
    reference_features = []
    transform = get_inference_transform()
    
    if os.path.exists(val_clear_dir):
        for f in sorted(os.listdir(val_clear_dir)):
            if f.endswith(('.jpg', '.png')):
                p = os.path.join(val_clear_dir, f)
                img = Image.open(p).convert("RGB")
                t_img = transform(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    feats = model.extract_features(t_img).cpu().numpy()[0]
                reference_features.append(feats)
                
    if reference_features:
        ref_arr = np.array(reference_features, dtype=np.float32)
        ref_path = os.path.join(output_dir, "reference_features.npy")
        np.save(ref_path, ref_arr)
        print(f"      Saved {len(ref_arr)} reference embeddings (dim: {ref_arr.shape[1]}) to {ref_path}")
        
    # 6. Safety Verification on Multi-Condition Test Suites
    print("Running initial multi-condition safety verification...")
    verify_res = run_safety_verification_suite(model, dataset_dir=dataset_dir, device=device)
    
    metadata = {
        "model_version": "v1.0.0-baseline",
        "architecture": "TrafficSignCNN",
        "num_classes": NUM_CLASSES,
        "embedding_dim": 128,
        "train_samples": len(train_files),
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "clear_accuracy": verify_res.get("current_clear_accuracy", 0.0),
        "verification_status": verify_res.get("status", "PASSED"),
        "verification_summary": verify_res
    }
    
    meta_path = os.path.join(output_dir, "active_model_meta.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"      Saved metadata to {meta_path}")
    print("=" * 60)
    print("TRAINING & CALIBRATION COMPLETED SUCCESSFULLY")
    print("=" * 60)
    return model, verify_res

if __name__ == "__main__":
    train_baseline_model(epochs=4, batch_size=32)
