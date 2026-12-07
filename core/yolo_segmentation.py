"""YOLOv8 instance segmentation of landslide scar and debris (paper Section 3.2.1).

The model shipped with this project is the **fine-tuned YOLOv8n-Seg released by
the authors of the paper** (``best.pt`` from
https://github.com/Horace-Lo/landslide-image-segmentation), renamed to
``models/landslide_yolov8n_seg.pt``. It is a genuine two-class landslide model
(``landslide scar`` / ``landslide debris``), not a generic COCO model.

If those weights are absent the module reports that clearly and refuses to
pass a COCO model off as a landslide model.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)

SCAR_CLASS = "landslide scar"
DEBRIS_CLASS = "landslide debris"

# RGB colours from the UI palette (ui/theme.py): amber for the scar and
# blue-grey for the debris, the same two colours the charts use.
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    SCAR_CLASS: (226, 167, 90),     # #e2a75a
    DEBRIS_CLASS: (127, 166, 196),  # #7fa6c4
}
FALLBACK_COLOR = (237, 237, 237)  # #ededed


@dataclass
class Detection:
    """One segmented instance."""

    index: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    mask: np.ndarray = field(repr=False)     # bool array, image resolution
    enabled: bool = True

    @property
    def pixel_area(self) -> int:
        return int(self.mask.sum())

    @property
    def width_px(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def height_px(self) -> float:
        return float(self.bbox[3] - self.bbox[1])

    def to_row(self) -> dict:
        x1, y1, x2, y2 = (round(float(v), 1) for v in self.bbox)
        return {
            "#": self.index,
            "Class": self.class_name,
            "Confidence": round(self.confidence, 3),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "Width (px)": round(self.width_px, 1),
            "Height (px)": round(self.height_px, 1),
            "Mask area (px)": self.pixel_area,
            "Use": self.enabled,
        }


@dataclass
class SegmentationResult:
    image_path: str
    image_width: int
    image_height: int
    detections: list[Detection]
    weights: str
    weights_kind: str  # "fine-tuned-landslide" | "unknown"
    conf_threshold: float
    class_names: dict[int, str]
    inference_ms: float = 0.0

    # -------------------------------------------------------------- #
    def active(self, class_name: str | None = None) -> list[Detection]:
        return [
            d for d in self.detections
            if d.enabled and (class_name is None or d.class_name == class_name)
        ]

    def union_mask(self, class_name: str) -> np.ndarray:
        dets = self.active(class_name)
        if not dets:
            return np.zeros((self.image_height, self.image_width), dtype=bool)
        out = np.zeros((self.image_height, self.image_width), dtype=bool)
        for d in dets:
            out |= d.mask
        return out

    def union_bbox(self, class_name: str) -> tuple[float, float, float, float] | None:
        """Bounding box enclosing every enabled instance of ``class_name``."""
        dets = self.active(class_name)
        if not dets:
            return None
        xs1 = min(d.bbox[0] for d in dets)
        ys1 = min(d.bbox[1] for d in dets)
        xs2 = max(d.bbox[2] for d in dets)
        ys2 = max(d.bbox[3] for d in dets)
        return (float(xs1), float(ys1), float(xs2), float(ys2))

    def mask_area(self, class_name: str) -> int:
        return int(self.union_mask(class_name).sum())

    def best_confidence(self, class_name: str) -> float | None:
        dets = self.active(class_name)
        return max((d.confidence for d in dets), default=None)

    @property
    def has_scar(self) -> bool:
        return bool(self.active(SCAR_CLASS))

    @property
    def has_debris(self) -> bool:
        return bool(self.active(DEBRIS_CLASS))


# --------------------------------------------------------------------------- #
@dataclass
class ModelStatus:
    available: bool
    kind: str
    path: str
    detail: str
    class_names: dict[int, str] = field(default_factory=dict)


def model_status(settings: Settings | None = None) -> ModelStatus:
    """Report what segmentation weights are actually present."""
    settings = settings or get_settings()
    path = Path(settings.yolo_weights)
    if not path.exists():
        return ModelStatus(
            False, "missing", str(path),
            "Fine-tuned landslide weights not found. Download best.pt from "
            "https://github.com/Horace-Lo/landslide-image-segmentation (branch 'main' "
            f"or 'image-dataset') and save it as {path}.",
        )
    try:
        from ultralytics import YOLO

        model = YOLO(str(path))
        names = {int(k): str(v) for k, v in model.names.items()}
    except Exception as exc:  # noqa: BLE001
        return ModelStatus(False, "unloadable", str(path), f"Weights could not be loaded: {exc}")

    lowered = {v.lower() for v in names.values()}
    if SCAR_CLASS in lowered and DEBRIS_CLASS in lowered:
        return ModelStatus(
            True, "fine-tuned-landslide", str(path),
            "Fine-tuned YOLOv8n-Seg released by the authors of the paper "
            "(classes: landslide scar, landslide debris).",
            names,
        )
    return ModelStatus(
        True, "unknown", str(path),
        "These weights do not expose the expected 'landslide scar' / 'landslide debris' "
        "classes, so they are NOT a landslide-specific model. Geometry results derived "
        "from them must not be presented as landslide segmentation.",
        names,
    )


_MODEL_CACHE: dict[str, object] = {}


def load_model(weights: str):
    """Load and cache a YOLO model."""
    if weights not in _MODEL_CACHE:
        from ultralytics import YOLO

        _MODEL_CACHE[weights] = YOLO(weights)
    return _MODEL_CACHE[weights]


def segment_image(
    image_path: str | Path, settings: Settings | None = None, *, conf: float | None = None
) -> SegmentationResult:
    """Run instance segmentation on one photograph."""
    import time

    import cv2

    settings = settings or get_settings()
    status = model_status(settings)
    if not status.available:
        raise FileNotFoundError(status.detail)

    image_path = str(image_path)
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise ValueError(f"Could not read image: {image_path}")
    height, width = bgr.shape[:2]

    model = load_model(settings.yolo_weights)
    threshold = settings.yolo_conf if conf is None else float(conf)

    t0 = time.perf_counter()
    result = model.predict(
        source=image_path, conf=threshold, iou=settings.yolo_iou,
        imgsz=settings.yolo_imgsz, verbose=False, retina_masks=True,
    )[0]
    elapsed = (time.perf_counter() - t0) * 1000.0

    names = {int(k): str(v) for k, v in result.names.items()}
    detections: list[Detection] = []

    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        masks = (
            result.masks.data.cpu().numpy() if result.masks is not None else None
        )
        for i in range(len(boxes)):
            if masks is not None and i < len(masks):
                m = masks[i]
                if m.shape != (height, width):
                    m = cv2.resize(
                        m.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST
                    )
                mask = m > 0.5
            else:
                # Box-only detection: use the box footprint so areas stay honest.
                mask = np.zeros((height, width), dtype=bool)
                x1, y1, x2, y2 = (int(round(v)) for v in boxes[i])
                mask[max(y1, 0) : y2, max(x1, 0) : x2] = True
            detections.append(
                Detection(
                    index=i + 1,
                    class_name=names.get(int(classes[i]), f"class_{classes[i]}"),
                    confidence=float(confs[i]),
                    bbox=tuple(float(v) for v in boxes[i]),  # type: ignore[arg-type]
                    mask=mask,
                )
            )

    return SegmentationResult(
        image_path=image_path,
        image_width=width,
        image_height=height,
        detections=detections,
        weights=settings.yolo_weights,
        weights_kind=status.kind,
        conf_threshold=threshold,
        class_names=names,
        inference_ms=elapsed,
    )


# --------------------------------------------------------------------------- #
# Mask post-processing (the paper manually adjusts over-segmented debris masks)
# --------------------------------------------------------------------------- #
def keep_largest_component(mask: np.ndarray, min_area_fraction: float = 0.05) -> np.ndarray:
    """Drop speckle components, keeping those above a fraction of the largest.

    Section 5.2.2 of the paper notes that over-segmentation produces "peppered"
    masks outside the main debris body, which inflates the bounding box and the
    volume. This gives the engineer a principled cleanup instead of guesswork.
    """
    import cv2

    if not mask.any():
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if n <= 2:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = areas.max()
    keep = {i + 1 for i, a in enumerate(areas) if a >= largest * min_area_fraction}
    return np.isin(labels, list(keep))


def bbox_from_mask(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


# --------------------------------------------------------------------------- #
# Visualisation
# --------------------------------------------------------------------------- #
def render_overlay(
    result: SegmentationResult,
    *,
    show_masks: bool = True,
    show_boxes: bool = True,
    show_labels: bool = True,
    alpha: float = 0.45,
    only_class: str | None = None,
    extra_boxes: list[tuple[str, tuple[float, float, float, float], tuple[int, int, int]]] | None = None,
) -> np.ndarray:
    """Draw masks, boxes and labels onto the photograph. Returns an RGB array."""
    import cv2

    bgr = cv2.imread(result.image_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    for det in result.detections:
        if not det.enabled:
            continue
        if only_class and det.class_name != only_class:
            continue
        colour = np.array(CLASS_COLORS.get(det.class_name, FALLBACK_COLOR), dtype=np.float32)
        if show_masks and det.mask.any():
            rgb[det.mask] = rgb[det.mask] * (1 - alpha) + colour * alpha

    out = rgb.astype(np.uint8).copy()
    scale = max(0.5, min(out.shape[1], out.shape[0]) / 900.0)
    thickness = max(2, int(round(2.4 * scale)))

    for det in result.detections:
        if not det.enabled:
            continue
        if only_class and det.class_name != only_class:
            continue
        colour = CLASS_COLORS.get(det.class_name, FALLBACK_COLOR)
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox)
        if show_boxes:
            cv2.rectangle(out, (x1, y1), (x2, y2), colour, thickness)
        if show_labels:
            label = f"{det.class_name} {det.confidence:.2f}"
            font_scale = 0.55 * scale
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness - 1)
            ty = max(y1, th + base + 4)
            cv2.rectangle(out, (x1, ty - th - base - 4), (x1 + tw + 8, ty), colour, -1)
            cv2.putText(
                out, label, (x1 + 4, ty - base - 2), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (10, 10, 10), max(1, thickness - 1), cv2.LINE_AA,
            )

    for label, (bx1, by1, bx2, by2), colour in (extra_boxes or []):
        p1, p2 = (int(round(bx1)), int(round(by1))), (int(round(bx2)), int(round(by2)))
        cv2.rectangle(out, p1, p2, colour, thickness)
        cv2.putText(
            out, label, (p1[0] + 4, max(p1[1] - 6, 16)), cv2.FONT_HERSHEY_SIMPLEX,
            0.55 * scale, colour, max(1, thickness - 1), cv2.LINE_AA,
        )

    return out
