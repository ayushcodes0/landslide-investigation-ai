"""Reference-object identification for pixel-scale estimation (paper Section 3.2.2).

The paper uses a multimodal LLM driven by three chained chain-of-thought
sub-prompts:

  1. identify a reliable vertical / horizontal reference object and give its
     bounding box;
  2. verify the box, score confidence 0-10, and revise the box if the score < 8;
  3. estimate the object's real height / length with reasoning.

Each sub-prompt returns strict JSON so the stages can be chained. That is
implemented in :func:`identify_reference_llm`.

Without a vision API two honest alternatives are provided:

  * :func:`propose_from_coco` - run a COCO-pretrained YOLOv8 detector and
    match detected everyday objects (person, car, bus, truck, traffic light,
    ...) against a published-dimension prior table. These are real detections
    with real priors, and are labelled ``source="coco-prior"``.
  * manual entry - the engineer types the box and the known dimension,
    labelled ``source="manual"``.

No dimension is ever assumed for an object the system cannot name.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Published / standard dimension priors (metres).
#   (nominal, low, high, note)
# Ranges are used directly as Monte Carlo sampling bounds.
# --------------------------------------------------------------------------- #
VERTICAL_PRIORS: dict[str, tuple[float, float, float, str]] = {
    "person":        (1.70, 1.60, 1.80, "Adult standing height."),
    "car":           (1.50, 1.40, 1.65, "Passenger car roof height."),
    "truck":         (3.20, 2.80, 3.60, "Medium/heavy-duty truck cab roof height."),
    "bus":           (3.20, 3.00, 3.50, "Single-deck bus roof height."),
    "motorcycle":    (1.10, 1.00, 1.25, "Motorcycle overall height."),
    "bicycle":       (1.05, 0.95, 1.15, "Bicycle overall height."),
    "traffic light": (0.90, 0.75, 1.10, "Three-aspect signal head housing."),
    "stop sign":     (0.75, 0.60, 0.90, "Regulatory sign face height."),
    "fire hydrant":  (0.80, 0.65, 1.00, "Pillar hydrant height."),
    "bench":         (0.85, 0.75, 0.95, "Public bench back height."),
}

HORIZONTAL_PRIORS: dict[str, tuple[float, float, float, str]] = {
    "car":        (4.50, 4.00, 5.00, "Passenger car overall length."),
    "bus":        (12.00, 10.50, 13.00, "Single-deck bus overall length."),
    "truck":      (7.50, 6.00, 10.00, "Medium/heavy-duty truck overall length."),
    "motorcycle": (2.10, 1.90, 2.30, "Motorcycle overall length."),
    "bicycle":    (1.75, 1.65, 1.85, "Bicycle overall length."),
    "person":     (0.45, 0.40, 0.55, "Adult shoulder breadth."),
    "bench":      (1.80, 1.50, 2.00, "Public bench length."),
}

# Objects an engineer commonly measures against, offered in the manual form.
MANUAL_LIBRARY: dict[str, tuple[float, float, float, str]] = {
    "Residential storey (floor-to-floor)": (3.00, 2.80, 3.30, "Typical residential floor height."),
    "Basketball court (length, FIBA)":     (28.00, 28.00, 28.00, "Standard FIBA full court length."),
    "Basketball court (width, FIBA)":      (15.00, 15.00, 15.00, "Standard FIBA full court width."),
    "Tennis court (length)":               (23.77, 23.77, 23.77, "Standard tennis court length."),
    "Road traffic lane (width)":           (3.50, 3.00, 3.75, "Typical urban traffic lane width."),
    "Highway guardrail (height)":          (1.10, 0.90, 1.20, "Vehicle parapet / guardrail height."),
    "Streetlight column (height)":         (9.00, 6.00, 12.00, "Urban streetlight column height."),
    "Shipping container (length, 20 ft)":  (6.06, 6.06, 6.06, "ISO 20 ft container length."),
    "Shipping container (height)":         (2.59, 2.59, 2.59, "ISO standard-height container."),
    "Single-storey house (eaves height)":  (3.00, 2.50, 3.50, "Single-storey dwelling eaves."),
    "Excavator (machine height)":          (3.10, 2.80, 3.50, "Tracked excavator cab roof height."),
    "Utility pole (height)":               (9.00, 7.00, 12.00, "Distribution utility pole."),
}


@dataclass
class ReferenceObject:
    """A reference object with a real-world dimension and its pixel extent."""

    role: str                 # "vertical" | "horizontal"
    name: str
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    dimension_m: float        # H_v for vertical, L_h for horizontal
    dimension_low: float
    dimension_high: float
    confidence: float         # 0-10, as in the paper's verification sub-prompt
    reasoning: str = ""
    occluded: bool = False
    source: str = "manual"    # "llm" | "coco-prior" | "manual"
    warnings: list[str] = field(default_factory=list)

    @property
    def pixel_extent(self) -> float:
        """(y2 - y1) for a vertical reference, (x2 - x1) for a horizontal one."""
        x1, y1, x2, y2 = self.bbox
        return float(y2 - y1) if self.role == "vertical" else float(x2 - x1)

    @property
    def pixel_scale(self) -> float | None:
        """s_v = H_v / (y2v - y1v)   or   s_h = L_h / (x2h - x1h)  [m/pixel]."""
        extent = self.pixel_extent
        if extent <= 0:
            return None
        return self.dimension_m / extent

    def to_row(self) -> dict:
        x1, y1, x2, y2 = (round(float(v), 1) for v in self.bbox)
        scale = self.pixel_scale
        return {
            "Role": self.role,
            "Object": self.name,
            "Real size (m)": round(self.dimension_m, 3),
            "Range (m)": f"{self.dimension_low:g}–{self.dimension_high:g}",
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "Pixel extent": round(self.pixel_extent, 1),
            "Scale (m/px)": round(scale, 5) if scale else None,
            "Confidence /10": round(self.confidence, 1),
            "Occluded": self.occluded,
            "Source": self.source,
        }


# --------------------------------------------------------------------------- #
# Local proposal from a COCO-pretrained detector
# --------------------------------------------------------------------------- #
@dataclass
class CocoCandidate:
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]


def detect_coco_objects(
    image_path: str, weights: str | None = None, conf: float = 0.30
) -> list[CocoCandidate]:
    """Detect everyday objects with a COCO-pretrained YOLOv8 detector."""
    from ultralytics import YOLO

    from config.settings import get_settings

    model = YOLO(weights or get_settings().coco_weights)
    result = model.predict(source=image_path, conf=conf, verbose=False)[0]
    names = {int(k): str(v) for k, v in result.names.items()}
    out: list[CocoCandidate] = []
    if result.boxes is None:
        return out
    for box, cls, cf in zip(
        result.boxes.xyxy.cpu().numpy(),
        result.boxes.cls.cpu().numpy().astype(int),
        result.boxes.conf.cpu().numpy(),
    ):
        out.append(
            CocoCandidate(
                class_name=names.get(int(cls), str(cls)),
                confidence=float(cf),
                bbox=tuple(float(v) for v in box),  # type: ignore[arg-type]
            )
        )
    return out


def propose_from_coco(
    image_path: str, weights: str | None = None, conf: float = 0.30
) -> tuple[list[ReferenceObject], list[CocoCandidate], list[str]]:
    """Turn COCO detections into reference-object proposals using the prior table.

    Returns ``(proposals, all_candidates, notes)``. Only classes that appear in
    the prior tables become proposals; everything else is listed but not used,
    because no dimension is known for it.
    """
    notes: list[str] = []
    try:
        candidates = detect_coco_objects(image_path, weights=weights, conf=conf)
    except Exception as exc:  # noqa: BLE001
        return [], [], [f"COCO detector unavailable: {exc}"]

    if not candidates:
        return [], [], ["The COCO detector found no recognisable everyday objects in this photo."]

    proposals: list[ReferenceObject] = []

    def best(priors: dict, role: str) -> ReferenceObject | None:
        scored = [
            (c, priors[c.class_name])
            for c in candidates
            if c.class_name in priors
        ]
        if not scored:
            return None
        # Prefer the most confident detection with the largest pixel extent,
        # because a bigger reference gives a better-conditioned pixel scale.
        def key(item):
            c, _ = item
            extent = (c.bbox[3] - c.bbox[1]) if role == "vertical" else (c.bbox[2] - c.bbox[0])
            return c.confidence * (extent ** 0.5)

        c, (nominal, lo, hi, note) = max(scored, key=key)
        return ReferenceObject(
            role=role,
            name=f"{c.class_name} (COCO detection)",
            bbox=c.bbox,
            dimension_m=nominal,
            dimension_low=lo,
            dimension_high=hi,
            # COCO detector confidence (0-1) mapped onto the paper's 0-10 scale.
            confidence=round(c.confidence * 10, 1),
            reasoning=f"{note} Detected by a COCO-pretrained YOLOv8 detector at "
                      f"confidence {c.confidence:.2f}; dimension taken from a standard "
                      f"prior, not measured on site.",
            source="coco-prior",
        )

    v = best(VERTICAL_PRIORS, "vertical")
    h = best(HORIZONTAL_PRIORS, "horizontal")
    if v:
        proposals.append(v)
    else:
        notes.append("No object with a known vertical dimension was detected.")
    if h:
        proposals.append(h)
    else:
        notes.append("No object with a known horizontal dimension was detected.")

    unknown = sorted({c.class_name for c in candidates} - set(VERTICAL_PRIORS) - set(HORIZONTAL_PRIORS))
    if unknown:
        notes.append(
            "Detected but not used as references (no published dimension prior): "
            + ", ".join(unknown)
        )
    return proposals, candidates, notes


# --------------------------------------------------------------------------- #
# Multimodal LLM chain-of-thought (reproduces the paper)
# --------------------------------------------------------------------------- #
CoT_SYSTEM = (
    "You are a geotechnical engineer estimating real-world scale from a landslide "
    "photograph. You reason step by step, you state when an object is occluded or "
    "ambiguous, and you never guess a dimension for an object you cannot name. "
    "You always answer with strict JSON and nothing else."
)

PROMPT_1 = """Step 1 of 3 — identify a reliable {role} reference object.

Examine the landslide photograph. Identify ONE object suitable for estimating the
{axis} pixel scale: it must be fully visible, not occluded, of a type whose
real-world {dimension_word} is known or reliably estimable, and in roughly the same
depth plane as the landslide.

Image size: {width} x {height} pixels. Coordinates are pixels, origin at the TOP-LEFT.

Return JSON:
{{"object": "<short name>",
  "reasoning": "<why this object is reliable>",
  "bbox": [x1, y1, x2, y2],
  "occluded": false,
  "found": true}}

If no suitable object exists, return {{"found": false, "reasoning": "<why>"}}.
"""

PROMPT_2 = """Step 2 of 3 — verify the bounding box.

Object: {object}
Proposed bounding box: {bbox}
Image size: {width} x {height} pixels.

Check whether the box tightly and completely envelopes the object. Score your
confidence from 0 to 10. If the score is below 8, revise the coordinates.

Return JSON:
{{"confidence": <0-10>,
  "bbox": [x1, y1, x2, y2],
  "revised": <true|false>,
  "occluded": <true|false>,
  "reasoning": "<what you checked>"}}
"""

PROMPT_3 = """Step 3 of 3 — estimate the real-world {dimension_word}.

Object: {object}
Verified bounding box: {bbox}

Estimate the object's real-world {dimension_word} in metres. If the object is a
countable structure (for example building storeys or bridge spans), state the
count you used. Give a plausible lower and upper bound. If the object is
partially occluded, estimate only the VISIBLE portion and say so.

Return JSON:
{{"dimension_m": <number>,
  "low_m": <number>,
  "high_m": <number>,
  "reasoning": "<how you arrived at it>",
  "count_used": "<e.g. '21 storeys x 3.0 m' or 'n/a'>"}}
"""


def identify_reference_llm(
    image_path: str,
    role: str,
    client,
    image_width: int,
    image_height: int,
    *,
    temperature: float | None = None,
) -> ReferenceObject | None:
    """Run the three chained sub-prompts for one reference object.

    Returns ``None`` when the model reports that no suitable object exists or a
    stage fails. Never substitutes a guess.
    """
    if not client.available:
        raise RuntimeError("vision LLM unavailable")

    axis = "vertical" if role == "vertical" else "horizontal"
    dimension_word = "height" if role == "vertical" else "length"
    warnings: list[str] = []

    data1, r1 = client.vision_json(
        CoT_SYSTEM,
        PROMPT_1.format(
            role=role, axis=axis, dimension_word=dimension_word,
            width=image_width, height=image_height,
        ),
        image_path,
        temperature=temperature,
    )
    if not data1 or not data1.get("found", True) or not data1.get("bbox"):
        return None

    name = str(data1.get("object", "unnamed object"))
    bbox = [float(v) for v in data1["bbox"]][:4]
    reasoning = str(data1.get("reasoning", ""))
    occluded = bool(data1.get("occluded", False))

    data2, _r2 = client.vision_json(
        CoT_SYSTEM,
        PROMPT_2.format(object=name, bbox=bbox, width=image_width, height=image_height),
        image_path,
        temperature=temperature,
    )
    confidence = 5.0
    if data2:
        try:
            confidence = float(data2.get("confidence", 5))
        except (TypeError, ValueError):
            confidence = 5.0
        if data2.get("bbox"):
            bbox = [float(v) for v in data2["bbox"]][:4]
        occluded = bool(data2.get("occluded", occluded))
        if confidence < 8:
            warnings.append(
                f"Verification confidence {confidence:.0f}/10 — the model revised or "
                "was unsure about the bounding box."
            )

    data3, _r3 = client.vision_json(
        CoT_SYSTEM,
        PROMPT_3.format(object=name, bbox=bbox, dimension_word=dimension_word),
        image_path,
        temperature=temperature,
    )
    if not data3 or data3.get("dimension_m") in (None, ""):
        return None
    try:
        nominal = float(data3["dimension_m"])
        low = float(data3.get("low_m", nominal * 0.85))
        high = float(data3.get("high_m", nominal * 1.15))
    except (TypeError, ValueError):
        return None
    if nominal <= 0:
        return None
    low, high = min(low, nominal), max(high, nominal)

    if occluded:
        warnings.append(
            "The model reported the reference object as occluded. Section 5.2.1 of the "
            "paper shows occlusion is a major source of error — verify this manually."
        )

    full_reasoning = " ".join(
        p for p in (reasoning, str(data3.get("reasoning", "")), str(data3.get("count_used", "")))
        if p and p != "n/a"
    )

    return ReferenceObject(
        role=role,
        name=name,
        bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
        dimension_m=nominal,
        dimension_low=low,
        dimension_high=high,
        confidence=confidence,
        reasoning=full_reasoning,
        occluded=occluded,
        source="llm",
        warnings=warnings,
    )


def build_llm_ensemble(
    image_path: str,
    role: str,
    client,
    image_width: int,
    image_height: int,
    n: int = 30,
    progress=None,
) -> list[ReferenceObject]:
    """Repeat the CoT chain ``n`` times at temperature 1 (paper Section 3.2.2).

    The returned list is the genuine ensemble: its length is the number of runs
    that actually succeeded, which the UI reports rather than assuming ``n``.
    """
    out: list[ReferenceObject] = []
    for i in range(n):
        try:
            ref = identify_reference_llm(
                image_path, role, client, image_width, image_height,
                temperature=client.settings.ensemble_temperature,
            )
            if ref is not None:
                out.append(ref)
        except Exception as exc:  # noqa: BLE001
            logger.warning("ensemble run %d failed: %s", i + 1, exc)
        if progress is not None:
            progress((i + 1) / n, len(out))
    return out
