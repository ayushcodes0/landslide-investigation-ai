"""Unit tests for the Monte Carlo uncertainty estimation."""
from __future__ import annotations

import numpy as np
import pytest

from core.geometry_calculator import GeometryError, compute_geometry
from core.monte_carlo import reject_outliers, simulate_from_ensemble, simulate_parametric
from core.reference_detection import ReferenceObject


def make_ref(role, dim, low, high, bbox):
    return ReferenceObject(
        role=role, name=f"test {role}", bbox=bbox,
        dimension_m=dim, dimension_low=low, dimension_high=high, confidence=9.0,
    )


# --------------------------------------------------------------------------- #
# Outlier rejection (paper: mean +/- 3 SD)
# --------------------------------------------------------------------------- #
def test_reject_outliers_removes_extreme_value():
    values = np.array([10.0] * 30 + [1000.0])
    kept, rejected = reject_outliers(values, n_sigma=3.0)
    assert 1000.0 in rejected
    assert len(kept) == 30


def test_reject_outliers_keeps_everything_when_tight():
    values = np.array([9.9, 10.0, 10.1, 10.0, 9.95, 10.05])
    kept, rejected = reject_outliers(values, n_sigma=3.0)
    assert rejected.size == 0
    assert kept.size == values.size


def test_reject_outliers_handles_constant_and_tiny_inputs():
    assert reject_outliers(np.array([5.0, 5.0, 5.0, 5.0]))[1].size == 0
    assert reject_outliers(np.array([1.0, 2.0]))[0].size == 2


# --------------------------------------------------------------------------- #
# Parametric mode
# --------------------------------------------------------------------------- #
def test_parametric_median_matches_the_deterministic_calculation():
    """With zero box tolerance and symmetric bounds, the median must land on
    the single-point deterministic answer."""
    v = make_ref("vertical", 63.0, 60.0, 66.0, (100, 50, 160, 650))      # s_v = 0.105
    h = make_ref("horizontal", 28.0, 27.0, 29.0, (200, 800, 600, 860))   # s_h = 0.07

    mc = simulate_parametric(
        vertical_ref=v, horizontal_ref=h,
        scar_bbox=(300, 100, 700, 400), debris_bbox=(320, 250, 760, 460),
        debris_area_px=50_000, perspective="ground", deposition_angle_deg=25.0,
        n_samples=20_000, bbox_tolerance_px=0.0, seed=7,
    )
    reference = compute_geometry(
        scar_bbox=(300, 100, 700, 400), debris_bbox=(320, 250, 760, 460),
        debris_area_px=50_000, s_v=0.105, s_h=0.07,
        perspective="ground", deposition_angle_deg=25.0,
    )
    assert mc.mode == "parametric"
    assert mc.debris_volume.median == pytest.approx(reference.debris_volume_m3, rel=0.03)
    assert mc.scar_height.median == pytest.approx(reference.scar_height_m, rel=0.03)
    assert mc.scar_width.median == pytest.approx(reference.scar_width_m, rel=0.03)


def test_parametric_is_reproducible_with_a_fixed_seed():
    v = make_ref("vertical", 2.0, 1.8, 2.2, (0, 0, 10, 100))
    h = make_ref("horizontal", 4.5, 4.0, 5.0, (0, 0, 200, 10))
    kwargs = dict(
        vertical_ref=v, horizontal_ref=h, scar_bbox=(0, 0, 400, 300),
        debris_bbox=(0, 150, 400, 320), debris_area_px=5_000,
        n_samples=3_000, bbox_tolerance_px=6.0, seed=123,
    )
    a = simulate_parametric(**kwargs)
    b = simulate_parametric(**kwargs)
    assert a.debris_volume.median == pytest.approx(b.debris_volume.median)


def test_confidence_interval_is_ordered_and_brackets_the_median():
    v = make_ref("vertical", 2.0, 1.5, 2.5, (0, 0, 10, 100))
    h = make_ref("horizontal", 4.5, 3.5, 5.5, (0, 0, 200, 10))
    mc = simulate_parametric(
        vertical_ref=v, horizontal_ref=h, scar_bbox=(0, 0, 400, 300),
        debris_bbox=(0, 150, 400, 320), debris_area_px=5_000,
        n_samples=8_000, bbox_tolerance_px=8.0, seed=5,
    )
    lo, hi = mc.debris_volume.ci(0.90)
    assert lo < mc.debris_volume.median < hi
    assert lo > 0


def test_wider_dimension_bounds_widen_the_interval():
    def run(low, high):
        v = make_ref("vertical", 2.0, low, high, (0, 0, 10, 100))
        h = make_ref("horizontal", 4.5, 4.4, 4.6, (0, 0, 200, 10))
        mc = simulate_parametric(
            vertical_ref=v, horizontal_ref=h, scar_bbox=(0, 0, 400, 300),
            debris_bbox=(0, 150, 400, 320), debris_area_px=5_000,
            n_samples=8_000, seed=11,
        )
        lo, hi = mc.debris_volume.ci(0.90)
        return hi - lo

    assert run(1.2, 2.8) > run(1.9, 2.1)


def test_invalid_samples_are_rejected_not_silently_used():
    """A debris box entirely below the scar yields F_d <= 0 for every sample."""
    v = make_ref("vertical", 2.0, 2.0, 2.0, (0, 0, 10, 100))
    h = make_ref("horizontal", 4.5, 4.5, 4.5, (0, 0, 200, 10))
    mc = simulate_parametric(
        vertical_ref=v, horizontal_ref=h,
        scar_bbox=(0, 0, 400, 300), debris_bbox=(0, 400, 400, 500),
        debris_area_px=5_000, n_samples=500, seed=3,
    )
    assert mc.n_valid == 0
    assert mc.n_rejected_invalid == 500


def test_all_volume_samples_are_non_negative_and_finite():
    v = make_ref("vertical", 3.0, 1.0, 9.0, (0, 0, 10, 100))
    h = make_ref("horizontal", 12.0, 6.0, 18.0, (0, 0, 200, 10))
    mc = simulate_parametric(
        vertical_ref=v, horizontal_ref=h, scar_bbox=(0, 0, 400, 300),
        debris_bbox=(0, 100, 400, 320), debris_area_px=20_000,
        n_samples=6_000, bbox_tolerance_px=12.0, seed=99,
    )
    s = mc.debris_volume.samples
    assert s.size > 0
    assert np.all(np.isfinite(s))
    assert np.all(s >= 0)


# --------------------------------------------------------------------------- #
# Ensemble mode
# --------------------------------------------------------------------------- #
def test_ensemble_mode_uses_the_supplied_responses():
    verticals = [
        make_ref("vertical", h, h, h, (0, 0, 10, 100))
        for h in (60.0, 62.0, 63.0, 64.0, 66.0)
    ]
    horizontals = [
        make_ref("horizontal", L, L, L, (0, 0, 400, 10))
        for L in (27.0, 28.0, 28.0, 29.0)
    ]
    mc = simulate_from_ensemble(
        verticals, horizontals,
        scar_bbox=(0, 0, 400, 300), debris_bbox=(0, 150, 400, 320),
        debris_area_px=10_000, perspective="ground", n_samples=5_000, seed=42,
    )
    assert mc.mode == "ensemble"
    assert mc.n_valid > 0
    # s_v pool is 60/100 .. 66/100
    assert 0.60 <= mc.s_v.median <= 0.66
    assert mc.s_h.median == pytest.approx(28.0 / 400, rel=0.05)
    assert "genuine ensemble" in " ".join(mc.notes)


def test_ensemble_mode_requires_both_axes():
    v = [make_ref("vertical", 2.0, 2.0, 2.0, (0, 0, 10, 100))]
    with pytest.raises(GeometryError):
        simulate_from_ensemble(
            v, [], scar_bbox=(0, 0, 400, 300), debris_bbox=(0, 150, 400, 320),
            debris_area_px=1_000,
        )


def test_summary_table_shape():
    v = make_ref("vertical", 2.0, 1.9, 2.1, (0, 0, 10, 100))
    h = make_ref("horizontal", 4.5, 4.4, 4.6, (0, 0, 200, 10))
    mc = simulate_parametric(
        vertical_ref=v, horizontal_ref=h, scar_bbox=(0, 0, 400, 300),
        debris_bbox=(0, 150, 400, 320), debris_area_px=5_000, n_samples=2_000,
    )
    rows = mc.summary_table()
    assert len(rows) == 6
    assert {"Quantity", "Unit", "Median", "Mean", "SD"} <= set(rows[0])
