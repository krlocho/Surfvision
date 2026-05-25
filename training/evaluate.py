"""Evaluate trained models and generate metrics."""

import argparse
import logging

from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def evaluate(model_path: str, dataset_path: str):
    """Run validation and print metrics."""
    logger.info("Evaluating model: %s", model_path)
    model = YOLO(model_path)

    results = model.val(data=dataset_path, plots=True, save_json=True)

    logger.info("=== Evaluation Results ===")
    logger.info("mAP@50: %.4f", results.box.map50)
    logger.info("mAP@50:95: %.4f", results.box.map)
    logger.info("Precision: %.4f", results.box.mp)
    logger.info("Recall: %.4f", results.box.mr)

    # Per-class results
    if hasattr(results.box, 'ap_class_index'):
        logger.info("\nPer-class AP@50:")
        for i, cls_idx in enumerate(results.box.ap_class_index):
            cls_name = results.names[cls_idx]
            ap50 = results.box.ap50[i]
            logger.info("  %s: %.4f", cls_name, ap50)

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLO model")
    parser.add_argument("--model", required=True, help="Path to model weights (.pt)")
    parser.add_argument("--dataset", required=True, help="Path to data.yaml")
    args = parser.parse_args()

    evaluate(args.model, args.dataset)


if __name__ == "__main__":
    main()
