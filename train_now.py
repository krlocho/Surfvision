"""Quick training script - run with: python train_now.py"""
import os, sys, shutil

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

print("Loading ultralytics...", flush=True)
from ultralytics import YOLO

data_yaml = os.path.abspath("datasets/surfers/data.yaml")
print(f"Dataset: {data_yaml}", flush=True)
print("Starting training: YOLOv8s, 30 epochs, MPS", flush=True)

model = YOLO("yolov8s.pt")

model.train(
    data=data_yaml,
    epochs=30,
    batch=16,
    imgsz=640,
    project="runs",
    name="surfer_detector",
    patience=10,
    save=True,
    plots=True,
    device="mps",
    workers=4,
    augment=True,
    exist_ok=True,
)

best = "runs/surfer_detector/weights/best.pt"
if os.path.exists(best):
    os.makedirs("models", exist_ok=True)
    shutil.copy2(best, "models/surfer_yolov8s.pt")
    print(f"\nDONE! Model saved to models/surfer_yolov8s.pt", flush=True)
else:
    print("ERROR: no best.pt found", flush=True)
