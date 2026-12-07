"""Photo gate for Module B: reject photographs that are not of a landslide.

Two signals, both from models already used by the app:

* the fine-tuned landslide segmenter (scar / debris detections), and
* the COCO-pretrained YOLOv8 detector (is a person filling the frame?).

A photo is rejected when the landslide model finds nothing, or when people
cover a large part of the frame and no landslide scar is found (portraits,
selfies, street and crowd scenes).
"""
from __future__ import annotations

from dataclasses import dataclass

PERSON_AREA_FRACTION = 0.15   # people together covering >= 15 % of the image


@dataclass
class PhotoCheck:
    ok: bool
    title: str = ""
    message: str = ""


def person_fraction(coco_candidates, width: int, height: int) -> float:
    """Fraction of the image covered by detected people (boxes summed, capped at 1)."""
    area = float(width * height) or 1.0
    total = 0.0
    for c in coco_candidates:
        if c.class_name != "person":
            continue
        x1, y1, x2, y2 = c.bbox
        total += max(0.0, x2 - x1) * max(0.0, y2 - y1) / area
    return min(total, 1.0)


def check_photo(seg, coco_candidates) -> PhotoCheck:
    """Decide whether a segmented photograph looks like a landslide."""
    has_scar = any("scar" in d.class_name for d in seg.detections)
    frac = person_fraction(coco_candidates, seg.image_width, seg.image_height)

    if frac >= PERSON_AREA_FRACTION and not has_scar:
        return PhotoCheck(
            False, "This is a photo of people",
            "This looks like a photo of people, not a landslide. "
            "Upload a photo of the landslide site showing the slope or debris.")
    if not seg.detections:
        return PhotoCheck(
            False, "Not a landslide photo",
            "No landslide scar or debris was found in this image. "
            "Upload a photo of the landslide site, or try a lower confidence threshold.")
    return PhotoCheck(True)
