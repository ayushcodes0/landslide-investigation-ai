"""Monte Carlo uncertainty estimation for landslide geometry (paper Section 3.2.2).

The paper runs each LLM sub-prompt 30 times at temperature 1, discards outliers
beyond mean +/- 3 SD, then performs Monte Carlo simulation by random sampling of
s_v, s_h and H_d,ave from the ensemble of responses. The median is reported as
the best estimate, with a 90% confidence interval.

Two sampling modes are provided, and the UI always states which one ran:

* ``ensemble``  - resamples from a genuine ensemble of LLM responses
  (API Mode). Only used when real responses exist.
* ``parametric`` - samples the reference dimensions from the stated
  low/high bounds and perturbs the bounding boxes by a configurable
  pixel tolerance (Local Mode / manual input). This is a labelled
  measurement-uncertainty analysis, NOT the paper's LLM ensemble.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.geometry_calculator import (
    BBox,
    GeometryError,
    correction_factor,
    debris_movement_fraction,
)


# --------------------------------------------------------------------------- #
# Outlier rejection
# --------------------------------------------------------------------------- #
def reject_outliers(values: np.ndarray, n_sigma: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Drop samples outside mean +/- n_sigma SD (the paper's criterion).

    Returns ``(kept, rejected)``.
    """
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size < 4:
        return finite, values[~np.isfinite(values)]
    mean, sd = float(finite.mean()), float(finite.std())
    if sd == 0:
        return finite, np.array([])
    mask = np.abs(finite - mean) <= n_sigma * sd
    return finite[mask], finite[~mask]


# --------------------------------------------------------------------------- #
@dataclass
class Distribution:
    name: str
    unit: str
    samples: np.ndarray = field(repr=False)

    @property
    def median(self) -> float:
        return float(np.median(self.samples)) if self.samples.size else float("nan")

    @property
    def mean(self) -> float:
        return float(np.mean(self.samples)) if self.samples.size else float("nan")

    @property
    def std(self) -> float:
        return float(np.std(self.samples)) if self.samples.size else float("nan")

    def ci(self, level: float = 0.90) -> tuple[float, float]:
        if not self.samples.size:
            return (float("nan"), float("nan"))
        lo = (1 - level) / 2 * 100
        return (
            float(np.percentile(self.samples, lo)),
            float(np.percentile(self.samples, 100 - lo)),
        )

    def summary_row(self, level: float = 0.90) -> dict:
        lo, hi = self.ci(level)
        return {
            "Quantity": self.name,
            "Unit": self.unit,
            "Median": round(self.median, 3),
            "Mean": round(self.mean, 3),
            "SD": round(self.std, 3),
            f"{int(level * 100)}% CI low": round(lo, 3),
            f"{int(level * 100)}% CI high": round(hi, 3),
        }


@dataclass
class MonteCarloResult:
    mode: str                       # "ensemble" | "parametric"
    n_requested: int
    n_valid: int
    n_rejected_invalid: int
    n_rejected_outlier: int
    scar_height: Distribution
    scar_width: Distribution
    debris_height_avg: Distribution
    debris_volume: Distribution
    s_v: Distribution
    s_h: Distribution
    ci_level: float = 0.90
    notes: list[str] = field(default_factory=list)

    def summary_table(self) -> list[dict]:
        return [
            d.summary_row(self.ci_level)
            for d in (
                self.scar_height, self.scar_width, self.debris_height_avg,
                self.debris_volume, self.s_v, self.s_h,
            )
        ]


# --------------------------------------------------------------------------- #
# Core simulation
# --------------------------------------------------------------------------- #
def _simulate(
    *,
    sv_samples: np.ndarray,
    sh_samples: np.ndarray,
    scar_bboxes: np.ndarray,
    debris_bboxes: np.ndarray | None,
    debris_area_px: int,
    alpha: float,
    mode: str,
    n_requested: int,
    notes: list[str],
    ci_level: float,
    reject_sigma: float,
) -> MonteCarloResult:
    n = len(sv_samples)
    heights, widths, h_avgs, volumes = [], [], [], []
    sv_keep, sh_keep = [], []
    invalid = 0

    for i in range(n):
        sv, sh = float(sv_samples[i]), float(sh_samples[i])
        if not (np.isfinite(sv) and np.isfinite(sh)) or sv <= 0 or sh <= 0:
            invalid += 1
            continue
        sx1, sy1, sx2, sy2 = (float(v) for v in scar_bboxes[i])
        if sy2 <= sy1 or sx2 <= sx1:
            invalid += 1
            continue

        h_s = (sy2 - sy1) * sv
        w_s = (sx2 - sx1) * sh

        if debris_bboxes is None:
            fraction = 0.0
        else:
            try:
                fraction, _ = debris_movement_fraction(
                    (sx1, sy1, sx2, sy2), tuple(float(v) for v in debris_bboxes[i])  # type: ignore[arg-type]
                )
            except GeometryError:
                invalid += 1
                continue
            if fraction <= 0:
                invalid += 1
                continue

        h_avg = 0.5 * fraction * h_s
        volume = debris_area_px * sv * sh * h_avg * alpha

        if not np.isfinite(volume) or volume < 0:
            invalid += 1
            continue

        heights.append(h_s)
        widths.append(w_s)
        h_avgs.append(h_avg)
        volumes.append(volume)
        sv_keep.append(sv)
        sh_keep.append(sh)

    volumes_arr = np.asarray(volumes, dtype=float)
    kept_vol, rejected_vol = reject_outliers(volumes_arr, reject_sigma)

    # Keep the other quantities aligned with the volume samples that survived.
    if volumes_arr.size and rejected_vol.size:
        keep_mask = np.isin(volumes_arr, kept_vol)
    else:
        keep_mask = np.ones(volumes_arr.shape, dtype=bool)

    def arr(values: list[float]) -> np.ndarray:
        a = np.asarray(values, dtype=float)
        return a[keep_mask] if a.size == keep_mask.size else a

    return MonteCarloResult(
        mode=mode,
        n_requested=n_requested,
        n_valid=int(keep_mask.sum()),
        n_rejected_invalid=invalid,
        n_rejected_outlier=int(rejected_vol.size),
        scar_height=Distribution("Scar height H_s", "m", arr(heights)),
        scar_width=Distribution("Scar width W_s", "m", arr(widths)),
        debris_height_avg=Distribution("Average debris height H_d,ave", "m", arr(h_avgs)),
        debris_volume=Distribution("Debris volume V_d", "m3", arr(volumes)),
        s_v=Distribution("Vertical pixel scale s_v", "m/px", arr(sv_keep)),
        s_h=Distribution("Horizontal pixel scale s_h", "m/px", arr(sh_keep)),
        ci_level=ci_level,
        notes=notes,
    )


# --------------------------------------------------------------------------- #
# Mode 1: resample a genuine LLM ensemble (paper's method)
# --------------------------------------------------------------------------- #
def simulate_from_ensemble(
    vertical_refs: list,
    horizontal_refs: list,
    *,
    scar_bbox: BBox,
    debris_bbox: BBox | None,
    debris_area_px: int,
    perspective: str = "ground",
    deposition_angle_deg: float = 25.0,
    n_samples: int = 10000,
    ci_level: float = 0.90,
    reject_sigma: float = 3.0,
    seed: int | None = 42,
) -> MonteCarloResult:
    """Monte Carlo over an ensemble of real LLM reference-object responses."""
    if not vertical_refs or not horizontal_refs:
        raise GeometryError(
            "Monte Carlo over the LLM ensemble needs at least one vertical and one "
            "horizontal reference response."
        )

    rng = np.random.default_rng(seed)
    sv_pool = np.array([r.pixel_scale for r in vertical_refs if r.pixel_scale], dtype=float)
    sh_pool = np.array([r.pixel_scale for r in horizontal_refs if r.pixel_scale], dtype=float)
    if sv_pool.size == 0 or sh_pool.size == 0:
        raise GeometryError("No usable pixel scales in the ensemble.")

    sv_pool, sv_out = reject_outliers(sv_pool, reject_sigma)
    sh_pool, sh_out = reject_outliers(sh_pool, reject_sigma)

    notes = [
        f"Resampled from a genuine ensemble of {len(vertical_refs)} vertical and "
        f"{len(horizontal_refs)} horizontal LLM responses.",
    ]
    if sv_out.size or sh_out.size:
        notes.append(
            f"Rejected {sv_out.size} vertical and {sh_out.size} horizontal ensemble "
            f"outliers beyond mean +/- {reject_sigma:g} SD."
        )

    sv = rng.choice(sv_pool, size=n_samples, replace=True)
    sh = rng.choice(sh_pool, size=n_samples, replace=True)
    scar = np.tile(np.asarray(scar_bbox, dtype=float), (n_samples, 1))
    debris = (
        np.tile(np.asarray(debris_bbox, dtype=float), (n_samples, 1))
        if debris_bbox is not None else None
    )
    alpha = correction_factor(perspective, deposition_angle_deg)

    return _simulate(
        sv_samples=sv, sh_samples=sh, scar_bboxes=scar, debris_bboxes=debris,
        debris_area_px=debris_area_px, alpha=alpha, mode="ensemble",
        n_requested=n_samples, notes=notes, ci_level=ci_level, reject_sigma=reject_sigma,
    )


# --------------------------------------------------------------------------- #
# Mode 2: parametric measurement-uncertainty analysis
# --------------------------------------------------------------------------- #
def _triangular(rng, low: float, mode: float, high: float, n: int) -> np.ndarray:
    """Triangular sampling; degenerates to a constant when low == high."""
    low, high = float(low), float(high)
    mode = float(min(max(mode, low), high))
    if high <= low:
        return np.full(n, mode, dtype=float)
    return rng.triangular(low, mode, high, n)


def simulate_parametric(
    *,
    vertical_ref,
    horizontal_ref,
    scar_bbox: BBox,
    debris_bbox: BBox | None,
    debris_area_px: int,
    perspective: str = "ground",
    deposition_angle_deg: float = 25.0,
    n_samples: int = 10000,
    bbox_tolerance_px: float = 0.0,
    ci_level: float = 0.90,
    reject_sigma: float = 3.0,
    seed: int | None = 42,
) -> MonteCarloResult:
    """Propagate stated dimension ranges and box tolerance through the equations.

    This is an honest measurement-uncertainty analysis. It is NOT the paper's
    30-response LLM ensemble, and the result is labelled ``mode="parametric"``.
    """
    rng = np.random.default_rng(seed)

    hv = _triangular(
        rng, vertical_ref.dimension_low, vertical_ref.dimension_m,
        vertical_ref.dimension_high, n_samples,
    )
    lh = _triangular(
        rng, horizontal_ref.dimension_low, horizontal_ref.dimension_m,
        horizontal_ref.dimension_high, n_samples,
    )

    def jitter(value: float) -> np.ndarray:
        if bbox_tolerance_px <= 0:
            return np.full(n_samples, value, dtype=float)
        return value + rng.normal(0.0, bbox_tolerance_px / 2.0, n_samples)

    vx1, vy1, vx2, vy2 = vertical_ref.bbox
    hx1, hy1, hx2, hy2 = horizontal_ref.bbox
    v_extent = jitter(vy2) - jitter(vy1)
    h_extent = jitter(hx2) - jitter(hx1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sv = np.where(v_extent > 0, hv / v_extent, np.nan)
        sh = np.where(h_extent > 0, lh / h_extent, np.nan)

    scar = np.column_stack([jitter(v) for v in scar_bbox])
    debris = (
        np.column_stack([jitter(v) for v in debris_bbox]) if debris_bbox is not None else None
    )
    alpha = correction_factor(perspective, deposition_angle_deg)

    notes = [
        "Parametric measurement-uncertainty analysis (no LLM ensemble was generated).",
        f"Vertical reference '{vertical_ref.name}': {vertical_ref.dimension_low:g}-"
        f"{vertical_ref.dimension_high:g} m (mode {vertical_ref.dimension_m:g} m).",
        f"Horizontal reference '{horizontal_ref.name}': {horizontal_ref.dimension_low:g}-"
        f"{horizontal_ref.dimension_high:g} m (mode {horizontal_ref.dimension_m:g} m).",
    ]
    if bbox_tolerance_px > 0:
        notes.append(
            f"Bounding-box edges perturbed with SD {bbox_tolerance_px / 2:g} px "
            f"(tolerance {bbox_tolerance_px:g} px)."
        )

    return _simulate(
        sv_samples=sv, sh_samples=sh, scar_bboxes=scar, debris_bboxes=debris,
        debris_area_px=debris_area_px, alpha=alpha, mode="parametric",
        n_requested=n_samples, notes=notes, ci_level=ci_level, reject_sigma=reject_sigma,
    )
