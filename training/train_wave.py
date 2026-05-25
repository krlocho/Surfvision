"""Fine-tune YOLOv8n on the Surf Detection (wave) dataset."""

import argparse
import logging
import os
import shutil

from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train(
    dataset_path: str = "datasets/waves/data.yaml",
    model_name: str = "yolov8n.pt",
    epochs: int = 150,
    batch_size: int = 16,
    img_size: int = 640,
    output_dir: str = "runs/wave",
):
    """Fine-tune YOLOv8 for wave detection.

    Uses aggressive augmentation because the wave dataset is small (855 images).
    """
    logger.info("Loading base model: %s", model_name)
    model = YOLO(model_name)

    logger.info("Training wave detection model (%d epochs)", epochs)
    model.train(
        data=dataset_path,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        project=output_dir,
        name="wave_train",
        patience=40,
        save=True,
        plots=True,
        augment=True,
        # Aggressive augmentation for small dataset
        hsv_h=0.02,
        hsv_s=0.6,
        hsv_v=0.4,
        degrees=8,
        translate=0.15,
        scale=0.4,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
    )

    # Copy best model
    best_path = os.path.join(output_dir, "wave_train", "weights", "best.pt")
    if os.path.exists(best_path):
        os.makedirs("models", exist_ok=True)
        dest = "models/wave_yolov8n.pt"
        shutil.copy2(best_path, dest)
        logger.info("Best wave model saved to: %s", dest)

    logger.info("Wave training complete!")


def main():
    parser = argparse.ArgumentParser(description="Train wave detection model")
    parser.add_argument("--dataset", default="datasets/waves/data.yaml")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--output", default="runs/wave")
    args = parser.parse_args()

    train(args.dataset, args.model, args.epochs, args.batch, args.img_size, args.output)


if __name__ == "__main__":
    main()
