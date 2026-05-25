"""Fine-tune YOLOv8n on the Surfer Spotting dataset."""

import argparse
import logging
import os

from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train(
    dataset_path: str = "datasets/surfers/data.yaml",
    model_name: str = "yolov8n.pt",
    epochs: int = 100,
    batch_size: int = 16,
    img_size: int = 640,
    output_dir: str = "runs/surfer",
    freeze_backbone_epochs: int = 10,
):
    """Fine-tune YOLOv8 for surfer detection.

    Strategy:
    - Start from COCO-pretrained weights
    - Freeze backbone for first N epochs (transfer learning)
    - Then unfreeze and train end-to-end
    """
    logger.info("Loading base model: %s", model_name)
    model = YOLO(model_name)

    # Phase 1: Frozen backbone
    if freeze_backbone_epochs > 0:
        logger.info("Phase 1: Training with frozen backbone (%d epochs)", freeze_backbone_epochs)
        model.train(
            data=dataset_path,
            epochs=freeze_backbone_epochs,
            batch=batch_size,
            imgsz=img_size,
            project=output_dir,
            name="phase1_frozen",
            freeze=10,  # Freeze first 10 layers (backbone)
            patience=20,
            save=True,
            plots=True,
        )

    # Phase 2: Full fine-tuning
    remaining_epochs = epochs - freeze_backbone_epochs
    if remaining_epochs > 0:
        logger.info("Phase 2: Full fine-tuning (%d epochs)", remaining_epochs)
        # Load best from phase 1
        if freeze_backbone_epochs > 0:
            best_path = os.path.join(output_dir, "phase1_frozen", "weights", "best.pt")
            if os.path.exists(best_path):
                model = YOLO(best_path)

        model.train(
            data=dataset_path,
            epochs=remaining_epochs,
            batch=batch_size,
            imgsz=img_size,
            project=output_dir,
            name="phase2_full",
            patience=30,
            save=True,
            plots=True,
            augment=True,
            # Augmentation parameters
            hsv_h=0.015,
            hsv_s=0.5,
            hsv_v=0.3,
            degrees=5,
            translate=0.1,
            scale=0.3,
            fliplr=0.5,
            mosaic=0.8,
        )

    # Copy best model to models directory
    best_path = os.path.join(output_dir, "phase2_full", "weights", "best.pt")
    if os.path.exists(best_path):
        os.makedirs("models", exist_ok=True)
        import shutil
        dest = "models/surfer_yolov8n.pt"
        shutil.copy2(best_path, dest)
        logger.info("Best surfer model saved to: %s", dest)
    else:
        logger.warning("No best model found at %s", best_path)

    logger.info("Surfer training complete!")


def main():
    parser = argparse.ArgumentParser(description="Train surfer detection model")
    parser.add_argument("--dataset", default="datasets/surfers/data.yaml")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--output", default="runs/surfer")
    args = parser.parse_args()

    train(args.dataset, args.model, args.epochs, args.batch, args.img_size, args.output)


if __name__ == "__main__":
    main()
