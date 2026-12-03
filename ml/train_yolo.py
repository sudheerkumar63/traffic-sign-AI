"""
Train/Fine-tune Ultralytics YOLO11n Classification on GTSRB Dataset.
- Loads pretrained yolo11n-cls.pt.
- Trains on dataset/yolo_gtsrb (train/val 43 classes).
- Uses CPU device.
- Saves best model to model_weights/yolo11n_gtsrb_best.pt.
- Exports training metrics to model_weights/yolo11n_training_summary.json.
"""

import os
import sys
import shutil
import json
import time

# Ensure root in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Crucial for sandbox and Windows permissions: set YOLO_CONFIG_DIR to local project directory
os.environ["YOLO_CONFIG_DIR"] = os.path.join(BASE_DIR, ".yolo_config")

def train_yolo(
    epochs: int = 5,
    imgsz: int = 64,
    batch: int = 64,
    base_model: str = "yolo11n-cls.pt"
):
    from ultralytics import YOLO

    model_path = os.path.join(BASE_DIR, base_model)
    data_dir = os.path.join(BASE_DIR, "dataset", "yolo_gtsrb")
    runs_dir = os.path.join(BASE_DIR, "runs", "classify")
    out_weights_dir = os.path.join(BASE_DIR, "model_weights")
    os.makedirs(out_weights_dir, exist_ok=True)

    print("=" * 60)
    print("TRAINING ULTRALYTICS YOLO11 CLASSIFIER ON GTSRB")
    print(f"Base Model: {model_path}")
    print(f"Data Dir:   {data_dir}")
    print(f"Epochs:     {epochs}")
    print(f"Image Size: {imgsz}")
    print(f"Batch Size: {batch}")
    print(f"Device:     CPU")
    print("=" * 60)

    start_time = time.time()
    model = YOLO(model_path)

    # Train classifier
    results = model.train(
        data=data_dir,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        workers=0,
        project=runs_dir,
        name="yolo11n_gtsrb",
        exist_ok=True,
        verbose=True
    )

    elapsed_time = time.time() - start_time
    print(f"\n[SUCCESS] YOLO training completed in {elapsed_time:.1f}s ({elapsed_time/60:.2f} mins)")

    # Locate best weights
    best_pt = os.path.join(runs_dir, "yolo11n_gtsrb", "weights", "best.pt")
    target_pt = os.path.join(out_weights_dir, "yolo11n_gtsrb_best.pt")

    if os.path.exists(best_pt):
        shutil.copy2(best_pt, target_pt)
        print(f"[Model Saved] Copied best weights to {target_pt} ({os.path.getsize(target_pt)/1024/1024:.2f} MB)")
    else:
        last_pt = os.path.join(runs_dir, "yolo11n_gtsrb", "weights", "last.pt")
        if os.path.exists(last_pt):
            shutil.copy2(last_pt, target_pt)
            print(f"[Model Saved] Copied last weights to {target_pt}")

    # Summary metrics
    summary = {
        "model_type": "Ultralytics YOLO11n-cls",
        "base_model": base_model,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch_size": batch,
        "device": "CPU",
        "training_time_seconds": round(elapsed_time, 2),
        "target_weights": target_pt,
        "weights_size_bytes": os.path.getsize(target_pt) if os.path.exists(target_pt) else 0
    }

    summary_file = os.path.join(out_weights_dir, "yolo11n_training_summary.json")
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Summary Saved] Training summary written to {summary_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--imgsz", type=int, default=64)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()

    train_yolo(epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)
