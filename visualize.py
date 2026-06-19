"""
visualize.py
------------
Annotation and visualisation module for YOLOv8 detection results.
Draws bounding boxes, labels, and confidence overlays on images.
Generates statistical summary charts for batch detection runs.

Author: Gunda LobyAI — AI Automation & Data Solutions
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from process_media import Detection, FrameResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Colour palette — deterministic per class_id
# ---------------------------------------------------------------------------

def _class_colour(class_id: int) -> tuple[int, int, int]:
    """Return a distinct BGR colour for a given class ID."""
    palette = [
        (220,  20,  60), ( 30, 144, 255), ( 50, 205,  50), (255, 165,   0),
        (138,  43, 226), (  0, 206, 209), (255,  20, 147), (  0, 128,   0),
        (255, 140,   0), ( 70, 130, 180), (188, 143, 143), (0,  250, 154),
        (255, 215,   0), (135,  35, 117), ( 64, 224, 208),
    ]
    r, g, b = palette[class_id % len(palette)]
    return (b, g, r)   # OpenCV is BGR


# ---------------------------------------------------------------------------
# Core annotation
# ---------------------------------------------------------------------------

class Annotator:
    """
    Draws detection results onto images using OpenCV.

    Parameters
    ----------
    line_thickness : int
        Bounding box line width in pixels.
    font_scale : float
        OpenCV font scale factor.
    alpha : float
        Opacity of the filled label background (0-1).
    """

    def __init__(
        self,
        line_thickness: int = 2,
        font_scale: float = 0.55,
        alpha: float = 0.65,
    ) -> None:
        self.line_thickness = line_thickness
        self.font_scale = font_scale
        self.alpha = alpha
        self.font = cv2.FONT_HERSHEY_SIMPLEX

    def annotate(
        self,
        image: np.ndarray,
        detections: list[Detection],
        show_confidence: bool = True,
        show_class_id: bool = False,
    ) -> np.ndarray:
        """
        Draw bounding boxes and labels on a copy of `image`.

        Parameters
        ----------
        image : np.ndarray
            BGR image array.
        detections : list[Detection]
        show_confidence : bool
            Append confidence % to the label.
        show_class_id : bool
            Prepend class integer ID to the label.

        Returns
        -------
        np.ndarray
            Annotated BGR image (original is not modified).
        """
        canvas = image.copy()

        for det in detections:
            colour = _class_colour(det.class_id)
            x1, y1, x2, y2 = (
                int(det.bbox.x1), int(det.bbox.y1),
                int(det.bbox.x2), int(det.bbox.y2),
            )

            # --- bounding box ---
            cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, self.line_thickness)

            # --- label text ---
            label_parts = []
            if show_class_id:
                label_parts.append(f"#{det.class_id}")
            label_parts.append(det.class_name)
            if show_confidence:
                label_parts.append(f"{det.confidence:.0%}")
            label = " ".join(label_parts)

            (tw, th), baseline = cv2.getTextSize(
                label, self.font, self.font_scale, self.line_thickness
            )
            lx, ly = x1, max(y1 - 5, th + 5)

            # semi-transparent background
            overlay = canvas.copy()
            cv2.rectangle(
                overlay,
                (lx, ly - th - baseline),
                (lx + tw + 4, ly + baseline),
                colour, -1,
            )
            cv2.addWeighted(overlay, self.alpha, canvas, 1 - self.alpha, 0, canvas)

            cv2.putText(
                canvas, label,
                (lx + 2, ly),
                self.font, self.font_scale,
                (255, 255, 255),
                self.line_thickness, cv2.LINE_AA,
            )

        # --- detection count overlay ---
        info = f"Detections: {len(detections)}"
        cv2.putText(
            canvas, info,
            (10, 28),
            self.font, 0.7,
            (255, 255, 255), 2, cv2.LINE_AA,
        )

        return canvas

    def annotate_from_result(
        self,
        image: np.ndarray,
        frame_result: FrameResult,
        **kwargs,
    ) -> np.ndarray:
        """Convenience wrapper — accepts a FrameResult directly."""
        return self.annotate(image, frame_result.detections, **kwargs)


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def save_annotated(
    source_path: str | Path,
    frame_result: FrameResult,
    output_dir: str | Path = "outputs/visualizations",
    suffix: str = "_annotated",
    annotator: Optional[Annotator] = None,
) -> Path:
    """
    Load an image, annotate it, and save the result.

    Returns
    -------
    Path to the saved annotated image.
    """
    import cv2 as _cv2
    src = Path(source_path)
    img = _cv2.imread(str(src))
    if img is None:
        raise IOError(f"Could not read image: {src}")

    ann = annotator or Annotator()
    annotated = ann.annotate_from_result(img, frame_result)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{src.stem}{suffix}.jpg"
    _cv2.imwrite(str(out_path), annotated, [int(_cv2.IMWRITE_JPEG_QUALITY), 95])
    logger.info("Saved annotated image → %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# Statistical summary charts (matplotlib / PIL fallback)
# ---------------------------------------------------------------------------

def plot_class_distribution(
    results: list[FrameResult],
    output_path: str | Path = "outputs/visualizations/class_distribution.png",
    title: str = "Object Class Distribution",
) -> Path:
    """
    Bar chart of total detections per class across all FrameResults.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts: dict[str, int] = {}
    for fr in results:
        for cls, n in fr.class_counts.items():
            counts[cls] = counts.get(cls, 0) + n

    if not counts:
        logger.warning("No detections to plot.")
        return Path(output_path)

    classes = sorted(counts.keys(), key=lambda c: -counts[c])
    values = [counts[c] for c in classes]
    colours = [
        "#%02x%02x%02x" % tuple(
            reversed(_class_colour(list(counts.keys()).index(c)))
        ) for c in classes
    ]

    fig, ax = plt.subplots(figsize=(max(8, len(classes) * 0.9), 5))
    bars = ax.bar(classes, values, color=colours, edgecolor="white", linewidth=0.8)
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Class", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.tick_params(axis="x", rotation=30)
    ax.set_facecolor("#f9f9f9")
    fig.patch.set_facecolor("#ffffff")
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved class distribution chart → %s", out)
    return out


def plot_confidence_histogram(
    results: list[FrameResult],
    output_path: str | Path = "outputs/visualizations/confidence_histogram.png",
    bins: int = 20,
) -> Path:
    """
    Histogram of confidence scores across all detections.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scores = [d.confidence for fr in results for d in fr.detections]
    if not scores:
        logger.warning("No confidences to plot.")
        return Path(output_path)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(scores, bins=bins, color="#2196F3", edgecolor="white", linewidth=0.6)
    ax.axvline(float(np.mean(scores)), color="#FF5722", linestyle="--",
               linewidth=1.5, label=f"Mean: {np.mean(scores):.2f}")
    ax.set_title("Detection Confidence Score Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Confidence Score", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.legend()
    ax.set_facecolor("#f9f9f9")
    fig.patch.set_facecolor("#ffffff")
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confidence histogram → %s", out)
    return out


def plot_benchmark_comparison(
    nano_stats: dict,
    small_stats: dict,
    output_path: str | Path = "outputs/visualizations/benchmark_comparison.png",
) -> Path:
    """
    Side-by-side bar chart comparing YOLOv8n vs YOLOv8s latency and FPS.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = ["YOLOv8n\n(nano)", "YOLOv8s\n(small)"]
    means = [nano_stats["mean_ms"], small_stats["mean_ms"]]
    stds  = [nano_stats["std_ms"],  small_stats["std_ms"]]
    fps   = [nano_stats["fps"],     small_stats["fps"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle("YOLOv8 Model Benchmark Comparison (CPU)", fontsize=13, fontweight="bold")

    # Latency
    bars = ax1.bar(models, means, yerr=stds, capsize=6,
                   color=["#4CAF50", "#FF9800"], edgecolor="white")
    ax1.bar_label(bars, labels=[f"{m:.1f} ms" for m in means], padding=6, fontsize=9)
    ax1.set_title("Mean Inference Latency")
    ax1.set_ylabel("Time (ms)")
    ax1.set_facecolor("#f9f9f9")

    # FPS
    bars2 = ax2.bar(models, fps, color=["#2196F3", "#9C27B0"], edgecolor="white")
    ax2.bar_label(bars2, labels=[f"{f:.1f} FPS" for f in fps], padding=6, fontsize=9)
    ax2.set_title("Estimated FPS")
    ax2.set_ylabel("Frames per second")
    ax2.set_facecolor("#f9f9f9")

    fig.patch.set_facecolor("#ffffff")
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved benchmark comparison → %s", out)
    return out


def plot_threshold_sweep(
    sweep_data: list[dict],
    output_path: str | Path = "outputs/visualizations/threshold_sweep.png",
    image_name: str = "test image",
) -> Path:
    """
    Line chart showing how detection count changes with confidence threshold.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    thresholds = [d["threshold"] for d in sweep_data]
    counts     = [d["detection_count"] for d in sweep_data]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(thresholds, counts, marker="o", linewidth=2, markersize=8, color="#E91E63")
    for t, c in zip(thresholds, counts):
        ax.annotate(
            str(c), (t, c),
            textcoords="offset points", xytext=(0, 10),
            ha="center", fontsize=10,
        )
    ax.set_title(f"Detection Count vs Confidence Threshold\n({image_name})",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Detections")
    ax.set_xticks(thresholds)
    ax.set_facecolor("#f9f9f9")
    fig.patch.set_facecolor("#ffffff")
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved threshold sweep chart → %s", out)
    return out


def create_detection_summary_grid(
    annotated_paths: list[Path],
    output_path: str | Path = "outputs/visualizations/summary_grid.jpg",
    grid_cols: int = 3,
    thumb_size: tuple[int, int] = (400, 300),
) -> Path:
    """
    Stitch multiple annotated images into a single summary grid image.
    """
    import cv2 as _cv2

    thumbs = []
    for p in annotated_paths:
        img = _cv2.imread(str(p))
        if img is not None:
            thumbs.append(_cv2.resize(img, thumb_size))

    if not thumbs:
        raise ValueError("No readable images for summary grid.")

    rows = (len(thumbs) + grid_cols - 1) // grid_cols
    pad_colour = (30, 30, 30)

    # Pad list to full grid
    while len(thumbs) < rows * grid_cols:
        thumbs.append(np.full((*reversed(thumb_size), 3), pad_colour, dtype=np.uint8))

    row_imgs = [
        np.hstack(thumbs[i * grid_cols:(i + 1) * grid_cols])
        for i in range(rows)
    ]
    grid = np.vstack(row_imgs)

    # Title banner
    banner = np.full((50, grid.shape[1], 3), (20, 20, 20), dtype=np.uint8)
    cv2.putText(
        banner, "Gunda LobyAI — YOLOv8 Object Detection Pipeline",
        (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
        (0, 200, 255), 2, cv2.LINE_AA,
    )
    final = np.vstack([banner, grid])

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    _cv2.imwrite(str(out), final, [int(_cv2.IMWRITE_JPEG_QUALITY), 92])
    logger.info("Saved summary grid → %s", out)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse, json
    from detector import YOLODetector
    from process_media import InferencePipeline

    logging.basicConfig(level=logging.INFO, format="%(levelname)s │ %(message)s")

    parser = argparse.ArgumentParser(description="Annotate an image with YOLO detections")
    parser.add_argument("image", help="Path to source image")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.5)
    args = parser.parse_args()

    det = YOLODetector.from_model_name(args.model, confidence=args.conf)
    pipe = InferencePipeline(det)
    result = pipe.process_image(args.image)
    out = save_annotated(args.image, result)
    print(f"Annotated image saved: {out}")
