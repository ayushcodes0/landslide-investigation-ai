"""Unit tests for the geometry equations (paper Section 3.2.2).

Every expected value below is computed by hand from the published formulas,
so these tests check the implementation against the paper, not against itself.
"""
from __future__ import annotations

import math

import pytest

from core.geometry_calculator import (
    GeometryError,
    compute_geometry,
    correction_factor,
    debris_movement_fraction,
    horizontal_pixel_scale,
    vertical_pixel_scale,
)


# --------------------------------------------------------------------------- #
# Pixel scales:  s_v = H_v / (y2v - y1v),  s_h = L_h / (x2h - x1h)
# --------------------------------------------------------------------------- #
def test_vertical_pixel_scale_hand_computed():
    # 63.0 m spanning 600 px  ->  0.105 m/px
    assert vertical_pixel_scale(63.0, (100, 50, 160, 650)) == pytest.approx(0.105)


def test_horizontal_pixel_scale_hand_computed():
    # 28.0 m (FIBA basketball court) spanning 400 px -> 0.07 m/px
    assert horizontal_pixel_scale(28.0, (200, 800, 600, 860)) == pytest.approx(0.07)


def test_pixel_scale_is_inverse_in_pixels():
    """Halving the pixel extent must double the metres-per-pixel scale."""
    a = vertical_pixel_scale(10.0, (0, 0, 10, 100))
    b = vertical_pixel_scale(10.0, (0, 0, 10, 50))
    assert b == pytest.approx(2 * a)


@pytest.mark.parametrize("bbox", [(0, 100, 10, 100), (0, 200, 10, 100)])
def test_vertical_scale_rejects_degenerate_box(bbox):
    with pytest.raises(GeometryError):
        vertical_pixel_scale(10.0, bbox)


@pytest.mark.parametrize("height", [0.0, -3.0])
def test_vertical_scale_rejects_nonpositive_height(height):
    with pytest.raises(GeometryError):
        vertical_pixel_scale(height, (0, 0, 10, 100))


def test_horizontal_scale_rejects_degenerate_box():
    with pytest.raises(GeometryError):
        horizontal_pixel_scale(10.0, (500, 0, 500, 10))


# --------------------------------------------------------------------------- #
# Correction factor: alpha = 1/sin(alpha_debris) at ground level, else 1
# --------------------------------------------------------------------------- #
def test_correction_factor_25_degrees_matches_paper():
    # 1 / sin(25 deg) = 2.36620...
    assert correction_factor("ground", 25.0) == pytest.approx(1 / math.sin(math.radians(25)))
    assert correction_factor("ground", 25.0) == pytest.approx(2.36620, abs=1e-5)


def test_correction_factor_above_ground_is_unity():
    assert correction_factor("above", 25.0) == 1.0
    # The angle must be ignored entirely when the photo is taken above ground.
    assert correction_factor("above", 5.0) == 1.0


def test_correction_factor_90_degrees_is_unity():
    assert correction_factor("ground", 90.0 - 1e-9) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("angle", [0.0, -10.0, 90.0, 120.0])
def test_correction_factor_rejects_invalid_angle(angle):
    with pytest.raises(GeometryError):
        correction_factor("ground", angle)


def test_correction_factor_rejects_unknown_perspective():
    with pytest.raises(GeometryError):
        correction_factor("satellite", 25.0)


# --------------------------------------------------------------------------- #
# Debris movement fraction: F_d = (y2s - y1d) / (y2s - y1s)
# --------------------------------------------------------------------------- #
def test_debris_fraction_hand_computed():
    # scar y: 100..400 (300 px); debris top y1d = 250 -> (400-250)/300 = 0.5
    value, warnings = debris_movement_fraction((300, 100, 700, 400), (320, 250, 760, 460))
    assert value == pytest.approx(0.5)
    assert warnings == []


def test_debris_fraction_is_one_when_tops_coincide():
    value, warnings = debris_movement_fraction((0, 100, 10, 400), (0, 100, 10, 500))
    assert value == pytest.approx(1.0)
    assert warnings == []


def test_debris_fraction_clamped_above_one_with_warning():
    # Debris box starts above the scar top -> raw F_d > 1, must clamp and warn.
    value, warnings = debris_movement_fraction((0, 100, 10, 400), (0, 40, 10, 500))
    assert value == 1.0
    assert warnings and "clamped" in warnings[0].lower()


def test_debris_fraction_zero_when_debris_below_scar():
    # Debris entirely below the scar bottom -> raw F_d <= 0.
    value, warnings = debris_movement_fraction((0, 100, 10, 400), (0, 450, 10, 600))
    assert value == 0.0
    assert warnings


def test_debris_fraction_rejects_degenerate_scar():
    with pytest.raises(GeometryError):
        debris_movement_fraction((0, 400, 10, 400), (0, 100, 10, 200))


# --------------------------------------------------------------------------- #
# Full chain, hand-computed end to end
# --------------------------------------------------------------------------- #
def test_full_geometry_chain_hand_computed():
    """s_v=0.105, s_h=0.07, scar 400x300 px, debris top 250, mask 50,000 px.

    H_s     = 300 * 0.105                         = 31.50 m
    W_s     = 400 * 0.07                          = 28.00 m
    F_d     = (400-250)/(400-100)                 = 0.5
    H_d,max = 0.5 * 31.50                         = 15.75 m
    H_d,ave = 0.5 * 15.75                         =  7.875 m
    Area    = 50000 * 0.105 * 0.07                = 367.5 m^2
    alpha   = 1/sin(25 deg)                       = 2.366202
    V_d     = 367.5 * 7.875 * 2.366202            = 6847.92 m^3
    """
    g = compute_geometry(
        scar_bbox=(300, 100, 700, 400),
        debris_bbox=(320, 250, 760, 460),
        debris_area_px=50_000,
        s_v=0.105, s_h=0.07,
        perspective="ground", deposition_angle_deg=25.0,
    )
    assert g.scar_height_m == pytest.approx(31.50)
    assert g.scar_width_m == pytest.approx(28.00)
    assert g.debris_fraction == pytest.approx(0.5)
    assert g.debris_height_max_m == pytest.approx(15.75)
    assert g.debris_height_avg_m == pytest.approx(7.875)
    assert g.debris_area_m2 == pytest.approx(367.5)
    assert g.alpha == pytest.approx(2.366202, abs=1e-6)
    assert g.debris_volume_m3 == pytest.approx(6847.92, abs=0.05)
    assert g.warnings == []
    assert len(g.steps()) == 10


def test_above_ground_photo_drops_the_alpha_correction():
    common = dict(
        scar_bbox=(300, 100, 700, 400), debris_bbox=(320, 250, 760, 460),
        debris_area_px=50_000, s_v=0.105, s_h=0.07, deposition_angle_deg=25.0,
    )
    ground = compute_geometry(perspective="ground", **common)
    above = compute_geometry(perspective="above", **common)
    assert above.alpha == 1.0
    assert above.debris_volume_m3 == pytest.approx(ground.debris_volume_m3 / ground.alpha)


def test_volume_scales_linearly_with_mask_area():
    common = dict(
        scar_bbox=(0, 0, 400, 300), debris_bbox=(0, 150, 400, 300),
        s_v=0.1, s_h=0.1, perspective="above",
    )
    a = compute_geometry(debris_area_px=10_000, **common)
    b = compute_geometry(debris_area_px=20_000, **common)
    assert b.debris_volume_m3 == pytest.approx(2 * a.debris_volume_m3)


def test_volume_scales_with_square_of_an_isotropic_scale_error():
    """A reference object misjudged by 2x in BOTH axes gives ~8x the volume.

    s_v and s_h each enter the area term, and s_v enters H_d,ave again, so the
    volume goes as s_v^2 * s_h. This is why the paper stresses reference-object
    reliability.
    """
    common = dict(
        scar_bbox=(0, 0, 400, 300), debris_bbox=(0, 150, 400, 300),
        debris_area_px=10_000, perspective="above",
    )
    base = compute_geometry(s_v=0.1, s_h=0.1, **common)
    doubled = compute_geometry(s_v=0.2, s_h=0.2, **common)
    assert doubled.debris_volume_m3 == pytest.approx(8 * base.debris_volume_m3)


def test_missing_scar_raises():
    with pytest.raises(GeometryError, match="scar"):
        compute_geometry(
            scar_bbox=None, debris_bbox=(0, 0, 10, 10), debris_area_px=100,
            s_v=0.1, s_h=0.1,
        )


def test_missing_debris_reports_scar_only_with_warning():
    g = compute_geometry(
        scar_bbox=(0, 0, 400, 300), debris_bbox=None, debris_area_px=0,
        s_v=0.1, s_h=0.1,
    )
    assert g.scar_height_m == pytest.approx(30.0)
    assert g.debris_volume_m3 == 0.0
    assert any("debris" in w.lower() for w in g.warnings)


@pytest.mark.parametrize("s_v,s_h", [(0.0, 0.1), (0.1, 0.0), (-0.1, 0.1)])
def test_nonpositive_scales_rejected(s_v, s_h):
    with pytest.raises(GeometryError):
        compute_geometry(
            scar_bbox=(0, 0, 400, 300), debris_bbox=(0, 150, 400, 300),
            debris_area_px=100, s_v=s_v, s_h=s_h,
        )


def test_zero_mask_area_warns_and_gives_zero_volume():
    g = compute_geometry(
        scar_bbox=(0, 0, 400, 300), debris_bbox=(0, 150, 400, 300),
        debris_area_px=0, s_v=0.1, s_h=0.1,
    )
    assert g.debris_volume_m3 == 0.0
    assert any("zero pixel area" in w for w in g.warnings)
