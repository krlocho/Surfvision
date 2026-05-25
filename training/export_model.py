"""Export trained models to ONNX format for portable inference."""

import argparse
import logging

from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def export(model_path: str, format: str = "onnx"):
    """Export a YOLO model to the specified format."""
    logger.info("Exporting model %s to %s", model_path, format)
    model = YOLO(model_path)
    model.export(format=format)
    logger.info("Export complete!")


def main():
    parser = argparse.ArgumentParser(description="Export YOLO model")
    parser.add_argument("--model", required=True, help="Path to model weights (.pt)")
    parser.add_argument("--format", default="onnx", choices=["onnx", "torchscript", "coreml", "tflite"])
    args = parser.parse_args()

    export(args.model, args.format)


if __name__ == "__main__":
    main()
