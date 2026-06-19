"""
detector.py
-----------
Model loading and configuration module for the YOLOv8 object detection pipeline.
Handles model initialization, validation, and baseline parameter management.

Author: Gunda LobyAI — AI Automation & Data Solutions
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class DetectionConfig:
    """Baseline detection parameters for the YOLO inference pipeline."""

    model_path: str = "yolov8n.pt"
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.45
    device: str = "cpu"          # "cpu" | "cuda" | "mps"
    image_size: int = 640        # inference resolution (pixels)
    max_detections: int = 300
    classes: Optional[list[int]] = None   # None = all 80 COCO classes
    verbose: bool = False

    # Business-use-case preset (retail / safety / traffic)
    use_case_classes: dict[str, list[int]] = field(default_factory=lambda: {
        "retail_inventory":     [0, 39, 40, 41, 42, 43, 44, 45, 46, 47, 73, 74, 75, 76, 77],
        "workplace_safety":     [0, 26, 27, 28, 39, 56, 60, 63, 67],
        "traffic_monitoring":   [1, 2, 3, 5, 6, 7],
    })

    def for_use_case(self, use_case: str) -> "DetectionConfig":
        """Return a copy of this config with classes filtered for a business use case."""
        if use_case not in self.use_case_classes:
            raise ValueError(
                f"Unknown use case '{use_case}'. "
                f"Choose from: {list(self.use_case_classes.keys())}"
            )
        from dataclasses import replace
        return replace(self, classes=self.use_case_classes[use_case])


# ---------------------------------------------------------------------------
# YOLODetector
# ---------------------------------------------------------------------------

class YOLODetector:
    """
    Wraps an Ultralytics YOLOv8 model with configuration management,
    warm-up, and metadata exposure.

    Parameters
    ----------
    config : DetectionConfig
        Detection hyper-parameters and model path.
    """

    def __init__(self, config: DetectionConfig | None = None) -> None:
        self.config = config or DetectionConfig()
        self._model = None
        self._load_time_ms: float = 0.0
        self._class_names: dict[int, str] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> "YOLODetector":
        """Download (if needed) and initialise the YOLO model. Returns self."""
        try:
            from ultralytics import YOLO
            logger.info("Loading model: %s", self.config.model_path)
            t0 = time.perf_counter()
            self._model = YOLO(self.config.model_path)
            self._load_time_ms = (time.perf_counter() - t0) * 1000
            self._class_names = self._model.names   # {0: 'person', 1: 'bicycle', …}
            logger.info(
                "Model loaded in %.1f ms | Classes: %d", self._load_time_ms, len(self._class_names)
            )
        except ImportError as exc:
            raise ImportError(
                "ultralytics is not installed. Run: pip install ultralytics"
            ) from exc
        return self

    def warm_up(self, runs: int = 3) -> None:
        """
        Run inference on a blank image to prime CUDA/CPU caches.
        Reduces latency spikes on the first real inference call.
        """
        self._require_loaded()
        import numpy as np
        dummy = np.zeros((self.config.image_size, self.config.image_size, 3), dtype=np.uint8)
        for _ in range(runs):
            self._model(
                dummy,
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                imgsz=self.config.image_size,
                device=self.config.device,
                verbose=False,
            )
        logger.info("Warm-up complete (%d runs).", runs)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def model(self):
        """Raw Ultralytics YOLO model object."""
        self._require_loaded()
        return self._model

    @property
    def class_names(self) -> dict[int, str]:
        return self._class_names

    @property
    def load_time_ms(self) -> float:
        return self._load_time_ms

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    # ------------------------------------------------------------------
    # Factory helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_model_name(
        cls,
        model_name: str = "yolov8n.pt",
        confidence: float = 0.5,
        **kwargs,
    ) -> "YOLODetector":
        """Convenience constructor — e.g. YOLODetector.from_model_name('yolov8s.pt')."""
        cfg = DetectionConfig(model_path=model_name, confidence_threshold=confidence, **kwargs)
        return cls(cfg).load()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _require_loaded(self) -> None:
        if self._model is None:
            raise RuntimeError("Model not loaded. Call detector.load() first.")

    def __repr__(self) -> str:
        status = "loaded" if self.is_loaded else "not loaded"
        return (
            f"YOLODetector(model={self.config.model_path!r}, "
            f"conf={self.config.confidence_threshold}, status={status})"
        )


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s │ %(message)s")
    detector = YOLODetector.from_model_name("yolov8n.pt", confidence=0.5)
    print(detector)
    print(f"Classes (first 10): { {k: v for k, v in list(detector.class_names.items())[:10]} }")
