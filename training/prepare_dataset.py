"""Download and prepare surf detection datasets from Roboflow."""

import os
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def download_surfer_dataset(api_key: str, output_dir: str = "datasets/surfers"):
    """Download the Surfer Spotting dataset from Roboflow."""
    from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    project = rf.workspace("surfline").project("surfer-spotting")
    version = project.version(1)

    dataset = version.download("yolov8", location=output_dir)
    logger.info("Surfer dataset downloaded to: %s", output_dir)
    return dataset


def download_wave_dataset(api_key: str, output_dir: str = "datasets/waves"):
    """Download the Surf Detection dataset from Roboflow."""
    from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    project = rf.workspace("surferdetection").project("surf-detection")
    version = project.version(1)

    dataset = version.download("yolov8", location=output_dir)
    logger.info("Wave dataset downloaded to: %s", output_dir)
    return dataset


def main():
    parser = argparse.ArgumentParser(description="Download surf datasets from Roboflow")
    parser.add_argument("--api-key", required=True, help="Roboflow API key")
    parser.add_argument("--dataset", choices=["surfers", "waves", "both"], default="both")
    parser.add_argument("--output-dir", default="datasets")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.dataset in ("surfers", "both"):
        download_surfer_dataset(args.api_key, os.path.join(args.output_dir, "surfers"))

    if args.dataset in ("waves", "both"):
        download_wave_dataset(args.api_key, os.path.join(args.output_dir, "waves"))

    logger.info("Dataset preparation complete!")


if __name__ == "__main__":
    main()
