"""
process_media.py
----------------
Inference pipeline for YOLOv8 object detection.
Accepts image paths or video files, runs detection, extracts structured
bounding-box data, and exports results to JSON for downstream auditing.

Author: Gunda LobyAI — AI Automation & Data Solutions
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Generator, Optional

import numpy as np

from detector import DetectionConfig, YOLODetector

logger = logging.getLogger(__name__)

# Supported media extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


# ---------------------------------------------------------------------------
# Detection result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class BoundingBox:
    """Normalised (0-1) and pixel bounding box coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    height: float
    centre_x: float
    centre_y: float


@dataclass
class Detection:
    """Single object detection from one inference pass."""
    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox
    track_id: Optional[int] = None


@dataclass
class FrameResult:
    """All detections for a single image or video frame."""
    source: str                      # file path or "frame_N"
    frame_index: int                 # 0 for images
    image_width: int
    image_height: int
    inference_time_ms: float
    detections: list[Detection]
    model_name: str
    confidence_threshold: float

    # ------------------------------------------------------------------
    # Derived metrics
    # ------------------------------------------------------------------

    @property
    def detection_count(self) -> int:
        return len(self.detections)

    @property
    def class_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for d in self.detections:
            counts[d.class_name] = counts.get(d.class_name, 0) + 1
        return counts

    def to_dict(self) -> dict:
        d = asdict(self)
        d["detection_count"] = self.detection_count
        d["class_counts"] = self.class_counts
        return d


# ---------------------------------------------------------------------------
# Inference pipeline
# ---------------------------------------------------------------------------

class InferencePipeline:
    """
    Runs YOLOv8 inference over images or video files and exports structured
    JSON results.

    Parameters
    ----------
    detector : YOLODetector
        A loaded detector instance.
    output_dir : str | Path
        Directory where JSON result files are saved.
    """

    def __init__(
        self,
        detector: YOLODetector,
        output_dir: str | Path = "outputs/detections",
    ) -> None:
        self.detector = detector
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_image(self, image_path: str | Path) -> FrameResult:
        """
        Run detection on a single image.

        Parameters
        ----------
        image_path : path-like
            Path to the input image.

        Returns
        -------
        FrameResult
            Structured detection result.
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {path.suffix}")

        import cv2
        img = cv2.imread(str(path))
        if img is None:
            raise IOError(f"Could not read image: {path}")

        h, w = img.shape[:2]
        result = self._run_inference(img, source=str(path), frame_index=0, w=w, h=h)
        self._save_json(result, stem=path.stem)
        logger.info(
            "%s → %d detection(s) in %.1f ms",
            path.name, result.detection_count, result.inference_time_ms,
        )
        return result

    def process_batch(self, image_paths: list[str | Path]) -> list[FrameResult]:
        """Process multiple images and return a list of FrameResults."""
        results = []
        for p in image_paths:
            try:
                results.append(self.process_image(p))
            except Exception as exc:
                logger.error("Failed to process %s: %s", p, exc)
        return results

    def process_video(
        self,
        video_path: str | Path,
        max_frames: Optional[int] = None,
        frame_step: int = 1,
    ) -> Generator[FrameResult, None, None]:
        """
        Yield FrameResult for each processed video frame.

        Parameters
        ----------
        video_path : path-like
        max_frames : int | None
            Stop after this many frames (None = entire video).
        frame_step : int
            Process every Nth frame (e.g. 2 = every other frame).
        """
        import cv2
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video not found: {path}")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {path}")

        frame_idx = 0
        processed = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % frame_step == 0:
                    h, w = frame.shape[:2]
                    result = self._run_inference(
                        frame,
                        source=str(path),
                        frame_index=frame_idx,
                        w=w,
                        h=h,
                    )
                    yield result
                    processed += 1
                    if max_frames and processed >= max_frames:
                        break
                frame_idx += 1
        finally:
            cap.release()

    def benchmark(
        self,
        image_path: str | Path,
        runs: int = 10,
    ) -> dict:
        """
        Measure inference latency over multiple runs.

        Returns
        -------
        dict with mean, std, min, max inference times (ms) and estimated FPS.
        """
        import cv2
        img = cv2.imread(str(image_path))
        h, w = img.shape[:2]
        times = []
        for _ in range(runs):
            r = self._run_inference(img, source="benchmark", frame_index=0, w=w, h=h)
            times.append(r.inference_time_ms)

        arr = np.array(times)
        stats = {
            "runs": runs,
            "mean_ms": float(arr.mean()),
            "std_ms": float(arr.std()),
            "min_ms": float(arr.min()),
            "max_ms": float(arr.max()),
            "fps": float(1000 / arr.mean()),
            "model": self.detector.config.model_path,
            "image_size": self.detector.config.image_size,
            "device": self.detector.config.device,
        }
        logger.info(
            "Benchmark [%s] → %.1f ms avg | %.1f FPS",
            self.detector.config.model_path, stats["mean_ms"], stats["fps"],
        )
        return stats

    def threshold_sweep(
        self,
        image_path: str | Path,
        thresholds: list[float] | None = None,
    ) -> list[dict]:
        """
        Run detection at multiple confidence thresholds and compare results.
        Useful for precision-recall trade-off analysis.
        """
        thresholds = thresholds or [0.3, 0.5, 0.7]
        import cv2
        img = cv2.imread(str(image_path))
        h, w = img.shape[:2]
        sweep_results = []

        original_conf = self.detector.config.confidence_threshold
        for t in thresholds:
            self.detector.config.confidence_threshold = t
            result = self._run_inference(img, source=str(image_path), frame_index=0, w=w, h=h)
            sweep_results.append({
                "threshold": t,
                "detection_count": result.detection_count,
                "class_counts": result.class_counts,
                "inference_time_ms": result.inference_time_ms,
            })
        self.detector.config.confidence_threshold = original_conf
        return sweep_results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_inference(
        self,
        img: np.ndarray,
        source: str,
        frame_index: int,
        w: int,
        h: int,
    ) -> FrameResult:
        cfg = self.detector.config
        t0 = time.perf_counter()
        raw = self.detector.model(
            img,
            conf=cfg.confidence_threshold,
            iou=cfg.iou_threshold,
            imgsz=cfg.image_size,
            device=cfg.device,
            classes=cfg.classes,
            verbose=cfg.verbose,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000

        detections = self._parse_results(raw[0], w=w, h=h)
        return FrameResult(
            source=source,
            frame_index=frame_index,
            image_width=w,
            image_height=h,
            inference_time_ms=round(elapsed_ms, 2),
            detections=detections,
            model_name=cfg.model_path,
            confidence_threshold=cfg.confidence_threshold,
        )

    def _parse_results(self, result, w: int, h: int) -> list[Detection]:
        """Extract Detection objects from a raw Ultralytics result."""
        detections: list[Detection] = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return detections

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = self.detector.class_names.get(cls_id, str(cls_id))
            bw = x2 - x1
            bh = y2 - y1
            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=round(conf, 4),
                    bbox=BoundingBox(
                        x1=round(x1, 2), y1=round(y1, 2),
                        x2=round(x2, 2), y2=round(y2, 2),
                        width=round(bw, 2), height=round(bh, 2),
                        centre_x=round(x1 + bw / 2, 2),
                        centre_y=round(y1 + bh / 2, 2),
                    ),
                    track_id=int(box.id[0]) if box.id is not None else None,
                )
            )
        return detections

    def _save_json(self, result: FrameResult, stem: str) -> Path:
        out = self.output_dir / f"{stem}_detections.json"
        with open(out, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
        return out


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse, sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s │ %(message)s")

    parser = argparse.ArgumentParser(description="YOLOv8 inference pipeline (Gunda LobyAI)")
    parser.add_argument("input", help="Path to image or video file")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--out", default="outputs/detections")
    args = parser.parse_args()

    detector = YOLODetector.from_model_name(args.model, confidence=args.conf)
    pipeline = InferencePipeline(detector, output_dir=args.out)
    result = pipeline.process_image(args.input)
    print(json.dumps(result.to_dict(), indent=2))
