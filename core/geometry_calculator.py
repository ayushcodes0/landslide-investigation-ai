"""Landslide geometry from pixel measurements (paper Sections 3.2.2, Fig. 6).

Equations implemented, exactly as published:

    s_v      = H_v / (y2v - y1v)                      vertical pixel scale   [m/px]
    s_h      = L_h / (x2h - x1h)                      horizontal pixel scale [m/px]
    H_s      = (y2s - y1s) * s_v                      scar height            [m]
    W_s      = (x2s - x1s) * s_h                      scar width             [m]
    F_d      = (y2s - y1d) / (y2s - y1s)              debris movement fraction [-]
    H_d,max  = F_d * H_s                              maximum debris height  [m]
    H_d,ave  = 0.5 * H_d,max                          average debris height  [m]
    V_d      = A_pixel * s_v * s_h * H_d,ave * alpha  debris volume          [m^3]

    alpha    = 1 / sin(alpha_debris)   for a ground-level photograph
    alpha    = 1                       for a photograph taken above ground

with alpha_debris = 25 degrees (residual friction angle of landslide debris,
after Sun et al., 2005, as adopted by the paper).

Every function validates its inputs and records a warning rather than silently
emitting a physically impossible number.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

BBox = tuple[float, float, float, float]  # x1, y1, x2, y2


class GeometryError(ValueError):
    """Raised when inputs cannot yield a meaningful geometry."""


# --------------------------------------------------------------------------- #
# Pixel scales
# --------------------------------------------------------------------------- #
def vertical_pixel_scale(height_m: float, bbox: BBox) -> float:
    """s_v = H_v / (y2v - y1v)."""
    _, y1, _, y2 = bbox
    extent = y2 - y1
    if extent <= 0:
        raise GeometryError("Vertical reference bounding box has zero or negative height.")
    if height_m <= 0:
        raise GeometryError("Vertical reference height must be positive.")
    return height_m / extent


def horizontal_pixel_scale(length_m: float, bbox: BBox) -> float:
    """s_h = L_h / (x2h - x1h)."""
    x1, _, x2, _ = bbox
    extent = x2 - x1
    if extent <= 0:
        raise GeometryError("Horizontal reference bounding box has zero or negative width.")
    if length_m <= 0:
        raise GeometryError("Horizontal reference length must be positive.")
    return length_m / extent


# --------------------------------------------------------------------------- #
# Correction factor
# --------------------------------------------------------------------------- #
def correction_factor(perspective: str, deposition_angle_deg: float = 25.0) -> float:
    """alpha = 1/sin(alpha_debris) at ground level, else 1.

    ``perspective`` is ``"ground"`` or ``"above"``.
    """
    if perspective not in {"ground", "above"}:
        raise GeometryError("perspective must be 'ground' or 'above'")
    if perspective == "above":
        return 1.0
    if not 0 < deposition_angle_deg < 90:
        raise GeometryError("Debris deposition angle must lie strictly between 0 and 90 degrees.")
    return 1.0 / math.sin(math.radians(deposition_angle_deg))


# --------------------------------------------------------------------------- #
# Debris movement fraction
# --------------------------------------------------------------------------- #
def debris_movement_fraction(scar_bbox: BBox, debris_bbox: BBox) -> tuple[float, list[str]]:
    """F_d = (y2s - y1d) / (y2s - y1s), clamped to the physical range (0, 1]."""
    _, y1s, _, y2s = scar_bbox
    _, y1d, _, _ = debris_bbox
    denominator = y2s - y1s
    if denominator <= 0:
        raise GeometryError("Scar bounding box has zero or negative height.")

    raw = (y2s - y1d) / denominator
    warnings: list[str] = []
    value = raw
    if raw > 1.0:
        warnings.append(
            f"F_d computed as {raw:.3f} (> 1): the debris bounding box starts above the top of "
            "the scar. Clamped to 1.0; check the segmentation masks."
        )
        value = 1.0
    elif raw <= 0.0:
        warnings.append(
            f"F_d computed as {raw:.3f} (<= 0): the debris bounding box lies entirely below the "
            "scar. The debris height cannot be derived from this geometry."
        )
        value = 0.0
    return value, warnings


# --------------------------------------------------------------------------- #
# Full geometry
# --------------------------------------------------------------------------- #
@dataclass
class GeometryResult:
    """Every intermediate quantity, so the UI can show the full working."""

    s_v: float
    s_h: float
    scar_height_m: float
    scar_width_m: float
    debris_fraction: float
    debris_height_max_m: float
    debris_height_avg_m: float
    debris_area_px: int
    debris_area_m2: float
    alpha: float
    perspective: str
    deposition_angle_deg: float
    debris_volume_m3: float
    scar_bbox: BBox | None = None
    debris_bbox: BBox | None = None
    warnings: list[str] = field(default_factory=list)

    def steps(self) -> list[dict]:
        """Ordered calculation trace for display in the report."""
        sb = self.scar_bbox or (0, 0, 0, 0)
        db = self.debris_bbox or (0, 0, 0, 0)
        return [
            {"Step": "Vertical pixel scale", "Symbol": "s_v",
             "Formula": "H_v / (y2v - y1v)",
             "Value": f"{self.s_v:.5f} m/px"},
            {"Step": "Horizontal pixel scale", "Symbol": "s_h",
             "Formula": "L_h / (x2h - x1h)",
             "Value": f"{self.s_h:.5f} m/px"},
            {"Step": "Scar height", "Symbol": "H_s",
             "Formula": f"({sb[3]:.1f} - {sb[1]:.1f}) x {self.s_v:.5f}",
             "Value": f"{self.scar_height_m:.2f} m"},
            {"Step": "Scar width", "Symbol": "W_s",
             "Formula": f"({sb[2]:.1f} - {sb[0]:.1f}) x {self.s_h:.5f}",
             "Value": f"{self.scar_width_m:.2f} m"},
            {"Step": "Debris movement fraction", "Symbol": "F_d",
             "Formula": f"({sb[3]:.1f} - {db[1]:.1f}) / ({sb[3]:.1f} - {sb[1]:.1f})",
             "Value": f"{self.debris_fraction:.3f}"},
            {"Step": "Maximum debris height", "Symbol": "H_d,max",
             "Formula": f"{self.debris_fraction:.3f} x {self.scar_height_m:.2f}",
             "Value": f"{self.debris_height_max_m:.2f} m"},
            {"Step": "Average debris height", "Symbol": "H_d,ave",
             "Formula": f"0.5 x {self.debris_height_max_m:.2f}",
             "Value": f"{self.debris_height_avg_m:.2f} m"},
            {"Step": "Debris planar area", "Symbol": "A_pixel x s_v x s_h",
             "Formula": f"{self.debris_area_px:,} px x {self.s_v:.5f} x {self.s_h:.5f}",
             "Value": f"{self.debris_area_m2:.1f} m2"},
            {"Step": "Correction factor", "Symbol": "alpha",
             "Formula": (f"1 / sin({self.deposition_angle_deg:g} deg)"
                         if self.perspective == "ground" else "1 (photo taken above ground)"),
             "Value": f"{self.alpha:.4f}"},
            {"Step": "Debris volume", "Symbol": "V_d",
             "Formula": "A_pixel x s_v x s_h x H_d,ave x alpha",
             "Value": f"{self.debris_volume_m3:,.1f} m3"},
        ]


def compute_geometry(
    *,
    scar_bbox: BBox | None,
    debris_bbox: BBox | None,
    debris_area_px: int,
    s_v: float,
    s_h: float,
    perspective: str = "ground",
    deposition_angle_deg: float = 25.0,
) -> GeometryResult:
    """Run the full geometry chain from pixel scales and segmentation boxes."""
    if s_v <= 0 or s_h <= 0:
        raise GeometryError("Pixel scales must be positive.")
    if scar_bbox is None:
        raise GeometryError(
            "No landslide scar was segmented, so the scar height and the debris height "
            "cannot be derived."
        )

    warnings: list[str] = []
    x1s, y1s, x2s, y2s = scar_bbox
    scar_height = (y2s - y1s) * s_v
    scar_width = (x2s - x1s) * s_h
    if scar_height <= 0 or scar_width <= 0:
        raise GeometryError("Scar bounding box is degenerate.")

    if debris_bbox is None:
        warnings.append(
            "No landslide debris was segmented. Debris height and volume are not reported."
        )
        alpha = correction_factor(perspective, deposition_angle_deg)
        return GeometryResult(
            s_v=s_v, s_h=s_h, scar_height_m=scar_height, scar_width_m=scar_width,
            debris_fraction=0.0, debris_height_max_m=0.0, debris_height_avg_m=0.0,
            debris_area_px=0, debris_area_m2=0.0, alpha=alpha, perspective=perspective,
            deposition_angle_deg=deposition_angle_deg, debris_volume_m3=0.0,
            scar_bbox=scar_bbox, debris_bbox=None, warnings=warnings,
        )

    fraction, frac_warnings = debris_movement_fraction(scar_bbox, debris_bbox)
    warnings.extend(frac_warnings)

    h_max = fraction * scar_height
    h_avg = 0.5 * h_max

    if debris_area_px <= 0:
        warnings.append("The debris mask has zero pixel area, so the volume evaluates to zero.")
    area_m2 = debris_area_px * s_v * s_h

    alpha = correction_factor(perspective, deposition_angle_deg)
    volume = area_m2 * h_avg * alpha

    if volume < 0:
        raise GeometryError("Computed a negative debris volume; inputs are inconsistent.")

    return GeometryResult(
        s_v=s_v, s_h=s_h,
        scar_height_m=scar_height, scar_width_m=scar_width,
        debris_fraction=fraction,
        debris_height_max_m=h_max, debris_height_avg_m=h_avg,
        debris_area_px=int(debris_area_px), debris_area_m2=area_m2,
        alpha=alpha, perspective=perspective,
        deposition_angle_deg=deposition_angle_deg,
        debris_volume_m3=volume,
        scar_bbox=scar_bbox, debris_bbox=debris_bbox,
        warnings=warnings,
    )
