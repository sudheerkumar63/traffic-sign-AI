"""
Official GTSRB Unseen Test Set Evaluation Suite.
Evaluates the trained TrafficSignCNN checkpoint on all 12,630 official unseen test images.
Computes:
- Overall Top-1 and Top-5 accuracy
- Per-class accuracy, precision, recall, and F1-score across all 43 classes
- Full 43x43 Confusion Matrix
- Top confusion pairs
- Generates model_weights/official_test_evaluation.json
"""

import os
import sys
import json
import time
from typing import Dict, Any, List
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score

# Ensure root in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ml.constants import NUM_CLASSES, GTSRB_CLASSES, CLASS_CATEGORIES
from ml.model import TrafficSignCNN
from ml.dataset_official import OfficialGTSRBDataset, get_official_eval_transforms

def evaluate_on_unseen_test_set(
    weights_path: str = "model_weights/active_model.pt",
    batch_size: int = 128,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> Dict[str, Any]:
    print(f"\n=======================================================")
    print(f"OFFICIAL GTSRB UNSEEN TEST SET BENCHMARK EVALUATION")
    print(f"Model Checkpoint: {weights_path}")
    print(f"Device:           {device.upper()}")
    print(f"=======================================================\n")

    if not os.path.exists(weights_path):
        # Fallback to baseline
        weights_path = "model_weights/baseline_gtsrb_cnn.pt"
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Model checkpoint not found at {weights_path}")

    # 1. Load Dataset
    eval_transform = get_official_eval_transforms(image_size=48)
    test_ds = OfficialGTSRBDataset(split="test", transform=eval_transform)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print(f"[Dataset] Loaded {len(test_ds)} official test samples from GT-final_test.csv")

    # 2. Load Model
    model = TrafficSignCNN(num_classes=NUM_CLASSES, embedding_dim=128).to(device)
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # 3. Run Inference
    all_preds: List[int] = []
    all_targets: List[int] = []
    top5_hits: int = 0
    total_samples: int = 0
    start_eval_t = time.time()

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1)

            # Top-1
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(labels.cpu().numpy().tolist())

            # Top-5
            _, top5_indices = torch.topk(probs, k=5, dim=1)
            for i in range(len(labels)):
                if labels[i] in top5_indices[i]:
                    top5_hits += 1

            total_samples += images.size(0)

    eval_latency = round(time.time() - start_eval_t, 2)
    ms_per_image = round((eval_latency / total_samples) * 1000, 2)
    print(f"[Inference] Completed in {eval_latency}s ({ms_per_image} ms/image)")

    # 4. Global Metrics
    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    
    top1_acc = float(accuracy_score(y_true, y_pred))
    top5_acc = float(top5_hits / total_samples)
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    # 5. Per-Class Metrics
    prec_per_class, rec_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(NUM_CLASSES)), zero_division=0
    )

    per_class_results: Dict[str, Any] = {}
    for cid in range(NUM_CLASSES):
        mask = (y_true == cid)
        class_total = int(np.sum(mask))
        class_correct = int(np.sum(y_pred[mask] == cid)) if class_total > 0 else 0
        acc = float(class_correct / class_total) if class_total > 0 else 0.0

        per_class_results[str(cid)] = {
            "class_id": cid,
            "class_name": GTSRB_CLASSES.get(cid, f"Class {cid}"),
            "category": CLASS_CATEGORIES.get(cid, "General"),
            "total_test_samples": class_total,
            "correct_predictions": class_correct,
            "accuracy": round(acc, 4),
            "accuracy_percentage": round(acc * 100, 2),
            "precision": round(float(prec_per_class[cid]), 4),
            "recall": round(float(rec_per_class[cid]), 4),
            "f1_score": round(float(f1_per_class[cid]), 4)
        }

    # 6. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    
    # Extract top misclassifications (off-diagonal)
    confusion_pairs = []
    for r in range(NUM_CLASSES):
        for c in range(NUM_CLASSES):
            if r != c and cm[r, c] > 0:
                confusion_pairs.append({
                    "true_class_id": r,
                    "true_class_name": GTSRB_CLASSES.get(r, f"Class {r}"),
                    "predicted_class_id": c,
                    "predicted_class_name": GTSRB_CLASSES.get(c, f"Class {c}"),
                    "count": int(cm[r, c]),
                    "percentage_of_true_class": round(float(cm[r, c] / max(1, np.sum(y_true == r))) * 100, 2)
                })

    confusion_pairs.sort(key=lambda x: x["count"], reverse=True)

    # 7. Build Full Report
    report = {
        "benchmark": "Official GTSRB Unseen Test Set",
        "weights_evaluated": os.path.abspath(weights_path),
        "total_test_images": total_samples,
        "evaluation_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "latency": {
            "total_seconds": eval_latency,
            "ms_per_image": ms_per_image
        },
        "overall_metrics": {
            "top1_accuracy": round(top1_acc, 4),
            "top1_accuracy_percentage": round(top1_acc * 100, 2),
            "top5_accuracy": round(top5_acc, 4),
            "top5_accuracy_percentage": round(top5_acc * 100, 2),
            "weighted_precision": round(float(prec_weighted), 4),
            "weighted_recall": round(float(rec_weighted), 4),
            "weighted_f1_score": round(float(f1_weighted), 4),
            "macro_precision": round(float(prec_macro), 4),
            "macro_recall": round(float(rec_macro), 4),
            "macro_f1_score": round(float(f1_macro), 4)
        },
        "per_class_metrics": per_class_results,
        "confusion_matrix_shape": [NUM_CLASSES, NUM_CLASSES],
        "top_misclassifications": confusion_pairs[:20],
        "full_confusion_matrix": cm.tolist()
    }

    out_json = "model_weights/official_test_evaluation.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[Report] Saved complete test evaluation report to {out_json}")

    print(f"\n=======================================================")
    print(f"OFFICIAL TEST RESULTS SUMMARY:")
    print(f"Total Test Samples:   {total_samples}")
    print(f"Top-1 Test Accuracy:  {top1_acc * 100:.2f}%")
    print(f"Top-5 Test Accuracy:  {top5_acc * 100:.2f}%")
    print(f"Weighted F1-Score:    {f1_weighted:.4f}")
    print(f"Weighted Precision:   {prec_weighted:.4f}")
    print(f"Weighted Recall:      {rec_weighted:.4f}")
    print(f"=======================================================\n")

    return report

if __name__ == "__main__":
    evaluate_on_unseen_test_set()
