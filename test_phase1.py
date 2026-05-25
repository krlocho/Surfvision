"""Phase 1 Test Script - Validates stream capture + basic detection.

Run: python test_phase1.py [youtube_url]

Opens a surf cam, runs YOLO detection (COCO 'person' as placeholder),
and displays annotated frames in an OpenCV window.

Press 'q' to quit.
"""

import sys
import time
import logging

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

from surfvision.capture.frame_buffer import FrameBuffer
from surfvision.capture.stream import StreamCapture

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("test_phase1")

# Default surf cam URL (Surfline-style or any YouTube live)
DEFAULT_URL = "https://www.youtube.com/watch?v=rnXIjl_Rzy4"


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL
    logger.info("Starting Phase 1 test with URL: %s", url)

    # Initialize components
    buffer = FrameBuffer(maxlen=30)
    capture = StreamCapture(youtube_url=url, buffer=buffer, target_fps=2)

    # Load COCO-pretrained YOLOv8n as placeholder (detects 'person')
    logger.info("Loading YOLOv8n (COCO pretrained)...")
    model = YOLO("yolov8n.pt")

    # Supervision annotators
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)

    # Start capture
    capture.start()
    logger.info("Waiting for frames...")

    # Give it a moment to connect
    time.sleep(3)

    if not capture.is_connected:
        logger.warning("Not connected yet, waiting longer...")
        time.sleep(10)

    frame_count = 0
    fps_start = time.time()

    try:
        while True:
            # Get latest frame
            item = buffer.get(timeout=5.0)
            if item is None:
                logger.warning("No frame received (buffer empty)")
                if not capture.is_connected:
                    logger.error("Stream disconnected. Waiting...")
                continue

            frame = item.frame
            timestamp = item.timestamp

            # Run YOLO detection (filter to 'person' class = 0)
            results = model(frame, conf=0.35, verbose=False)[0]
            detections = sv.Detections.from_ultralytics(results)

            # Filter to person class only
            if len(detections) > 0:
                person_mask = detections.class_id == 0
                detections = detections[person_mask]

            # Create labels
            labels = [
                f"person {conf:.2f}"
                for conf in (detections.confidence if len(detections) > 0 else [])
            ]

            # Annotate frame
            annotated = box_annotator.annotate(scene=frame.copy(), detections=detections)
            annotated = label_annotator.annotate(
                scene=annotated, detections=detections, labels=labels
            )

            # Draw info overlay
            frame_count += 1
            elapsed = time.time() - fps_start
            processing_fps = frame_count / elapsed if elapsed > 0 else 0

            info_lines = [
                f"SurfVision AI - Phase 1 Test",
                f"Persons detected: {len(detections)}",
                f"Processing FPS: {processing_fps:.1f}",
                f"Frames captured: {capture.frames_captured}",
                f"Stream: {'Connected' if capture.is_connected else 'Disconnected'}",
            ]

            y_offset = 30
            for line in info_lines:
                cv2.putText(
                    annotated, line, (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                )
                y_offset += 25

            # Show frame
            cv2.imshow("SurfVision AI - Phase 1", annotated)

            # Check for quit key
            if cv2.waitKey(1) & 0xFF == ord("q"):
                logger.info("User pressed 'q', exiting")
                break

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        capture.stop()
        cv2.destroyAllWindows()

    logger.info("Phase 1 test complete. Processed %d frames.", frame_count)


if __name__ == "__main__":
    main()
