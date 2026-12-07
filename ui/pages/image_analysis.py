"""Photograph (Module B): segmentation, scale, geometry and volume."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import SAMPLE_IMAGES_DIR, get_settings
from core.geometry_calculator import (
    GeometryError,
    compute_geometry,
    correction_factor,
    horizontal_pixel_scale,
    vertical_pixel_scale,
)
from core.llm_client import get_llm_client
from core.photo_check import check_photo
from core.monte_carlo import simulate_from_ensemble, simulate_parametric
from core.reference_detection import (
    HORIZONTAL_PRIORS,
    MANUAL_LIBRARY,
    VERTICAL_PRIORS,
    ReferenceObject,
    build_llm_ensemble,
    detect_coco_objects,
    propose_from_coco,
)
from core.state import log_activity, reset_module_b
from core.yolo_segmentation import (
    DEBRIS_CLASS,
    SCAR_CLASS,
    bbox_from_mask,
    keep_largest_component,
    model_status,
    render_overlay,
    segment_image,
)
from ui.components import empty, formula, label, page_header, section, source, stats, styled_plot
from ui.theme import BODY, DEBRIS, TEXT

#: Photographs in which the fine-tuned model segments BOTH a scar and debris,
#: which is what the geometry chain needs. They are listed first so the default
#: selection runs the whole pipeline rather than stopping at a missing scar.
_WITH_SCAR_AND_DEBRIS = (
    "Big_Landslied_in_Dharan_Nepal",
    "Cloudburst_damage_of_Hiroshima",
    "Mudslide_R477",
)


def _sample_images() -> list[Path]:
    files = [
        p for p in SAMPLE_IMAGES_DIR.glob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    return sorted(
        files, key=lambda p: (not p.name.startswith(_WITH_SCAR_AND_DEBRIS), p.name)
    )


def _run_segmentation(path: Path, conf: float) -> None:
    reset_module_b()
    with st.spinner("Segmenting"):
        seg = segment_image(path, conf=conf)
        try:
            coco = detect_coco_objects(str(path), conf=0.30)
        except Exception:  # noqa: BLE001 - the gate must never block a valid photo
            coco = []
    verdict = check_photo(seg, coco)
    if not verdict.ok:
        st.session_state.photo_rejected = (verdict.title, verdict.message)
        log_activity(f"Rejected {path.name}: {verdict.title}")
        return
    st.session_state.image_path = str(path)
    st.session_state.segmentation = seg
    st.session_state.images_processed += 1
    log_activity(f"Segmented {path.name}: {len(seg.detections)} instance(s)")


def _upload_section() -> None:
    settings = get_settings()
    ms = model_status(settings)

    section(1, "Segment the photograph", "Find the landslide scar and the debris.")
    if ms.kind == "fine-tuned-landslide":
        source("model", "the authors' released weights")
    elif ms.available:
        st.error(f"These weights are not a landslide model. {ms.detail}")
    else:
        st.error(ms.detail)
        return

    left, right = st.columns(2, gap="large")
    with left:
        uploaded = st.file_uploader("Site photograph", type=["jpg", "jpeg", "png"])
        if uploaded is not None and st.button("Segment upload", type="primary"):
            tmp = Path(tempfile.gettempdir()) / f"lsai_{uploaded.name}"
            tmp.write_bytes(uploaded.getbuffer())
            _run_segmentation(tmp, st.session_state.get("seg_conf", settings.yolo_conf))
            st.rerun()
    with right:
        samples = _sample_images()
        if samples:
            choice = st.selectbox("Or a sample photograph", samples, format_func=lambda p: p.name)
            if st.button("Use sample"):
                _run_segmentation(choice, st.session_state.get("seg_conf", settings.yolo_conf))
                st.rerun()
            st.caption("Openly licensed photographs from Wikimedia Commons.")
    st.slider("Confidence threshold", 0.05, 0.90, float(settings.yolo_conf), 0.05,
              key="seg_conf", help="The paper uses 0.25.")


def _segmentation_section() -> None:
    seg = st.session_state.get("segmentation")
    if seg is None:
        return

    stats([
        (f"{seg.best_confidence(SCAR_CLASS):.2f}" if seg.has_scar else "none", "scar confidence",
         "" if seg.has_scar else "warn"),
        (f"{seg.best_confidence(DEBRIS_CLASS):.2f}" if seg.has_debris else "none",
         "debris confidence", "" if seg.has_debris else "warn"),
        (f"{seg.mask_area(DEBRIS_CLASS):,}", "debris pixels"),
        (len(seg.detections), "instances"),
    ])

    overlay = render_overlay(seg)
    st.image(overlay, use_container_width=True,
             caption=f"{Path(seg.image_path).name} · amber = scar, blue = debris")

    with st.expander("Edit instances"):
        st.caption("Untick an instance to leave it out of the geometry.")
        editor = st.data_editor(
            pd.DataFrame([d.to_row() for d in seg.detections]),
            use_container_width=True, hide_index=True, key="det_editor",
            disabled=["#", "Class", "Confidence", "Width (px)", "Height (px)", "Mask area (px)"],
        )
        changed = False
        for det, (_, row) in zip(seg.detections, editor.iterrows()):
            if bool(row["Use"]) != det.enabled:
                det.enabled = bool(row["Use"])
                changed = True
            new_box = (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))
            # The table rounds coordinates to 0.1 px; only a larger change is an edit.
            if any(abs(n - o) > 0.06 for n, o in zip(new_box, det.bbox)):
                det.bbox = new_box
                changed = True
        if changed:
            st.session_state.geometry = None
            st.session_state.monte_carlo = None
            st.caption("Edited. Recompute the geometry below.")
        if st.button("Remove speckle"):
            removed = 0
            for det in seg.detections:
                cleaned = keep_largest_component(det.mask)
                if cleaned.sum() < det.mask.sum():
                    removed += int(det.mask.sum() - cleaned.sum())
                    det.mask = cleaned
                    nb = bbox_from_mask(cleaned)
                    if nb:
                        det.bbox = nb
            st.caption(f"Removed {removed:,} stray pixels, as the paper does by hand (§5.2.2).")
            log_activity("Cleaned speckle from segmentation masks")

    if not seg.has_scar:
        st.warning("No scar found, so the scar height and the volume cannot be computed. "
                   "Try a lower threshold or a photo that shows the whole scar.")


def _llm_references(seg, client, settings) -> None:
    if not client.available:
        st.info("Needs a vision-capable LLM. Set OPENAI_API_KEY, or use another method.")
        return
    n_runs = st.number_input("Runs (the paper uses 30)", 1, 50, settings.llm_ensemble_size)
    st.caption(f"Up to {int(n_runs) * 6} vision API calls.")
    if st.button("Run", type="primary", key="run_llm_refs"):
        bar = st.progress(0.0)
        ensemble = {}
        for axis_i, role in enumerate(("vertical", "horizontal")):
            def cb(frac, ok, role=role, axis_i=axis_i):
                bar.progress((axis_i + frac) / 2, text=f"{role}: {ok} responses")
            ensemble[role] = build_llm_ensemble(
                seg.image_path, role, client, seg.image_width, seg.image_height,
                n=int(n_runs), progress=cb,
            )
        bar.empty()
        st.session_state.llm_ensemble = ensemble
        refs = [v[0] for v in ensemble.values() if v]
        if refs:
            st.session_state.references = refs
        log_activity(f"LLM ensemble: {len(ensemble.get('vertical', []))} vertical / "
                     f"{len(ensemble.get('horizontal', []))} horizontal responses")

    for role, refs in (st.session_state.get("llm_ensemble") or {}).items():
        label(f"{role.title()}: {len(refs)} of {int(n_runs)} runs returned an object")
        if refs:
            st.dataframe(pd.DataFrame([r.to_row() for r in refs]),
                         use_container_width=True, hide_index=True, height=200)


def _coco_references(seg, settings) -> None:
    st.caption("Everyday objects found by a COCO detector, sized with published averages. "
               "Not a measurement.")
    if st.button("Find objects"):
        with st.spinner("Detecting"):
            proposals, candidates, notes = propose_from_coco(
                seg.image_path, weights=settings.coco_weights)
        st.session_state["coco_proposals"] = proposals
        st.session_state["coco_notes"] = notes
        st.session_state["coco_candidates"] = candidates
    for note in st.session_state.get("coco_notes") or []:
        st.caption(note)
    proposals = st.session_state.get("coco_proposals") or []
    if proposals:
        st.dataframe(pd.DataFrame([p.to_row() for p in proposals]),
                     use_container_width=True, hide_index=True)
        if st.button("Use these"):
            st.session_state.references = list(proposals)
            st.session_state.geometry = None
            st.session_state.monte_carlo = None
            log_activity("Adopted COCO-derived reference objects")
            st.rerun()


def _manual_references(seg) -> None:
    st.caption("The lower and upper bounds become the Monte Carlo range.")
    for role, priors in (("vertical", VERTICAL_PRIORS), ("horizontal", HORIZONTAL_PRIORS)):
        with st.expander(f"{role.title()} object", expanded=(role == "vertical")):
            library = {**MANUAL_LIBRARY, **{f"{k} ({role})": v for k, v in priors.items()}}
            pick = st.selectbox("Known object", ["Custom"] + list(library), key=f"lib_{role}")
            if pick != "Custom":
                nom, lo, hi, note = library[pick]
                default_name = pick
            else:
                nom, lo, hi, note = 1.70, 1.60, 1.80, ""
                default_name = ""
            name = st.text_input("Name", default_name, key=f"name_{role}")
            c1, c2, c3 = st.columns(3)
            dim = c1.number_input(f"{'Height' if role == 'vertical' else 'Length'} (m)",
                                  0.01, 500.0, float(nom), 0.05, key=f"dim_{role}")
            low = c2.number_input("Lower (m)", 0.01, 500.0, float(lo), 0.05, key=f"low_{role}")
            high = c3.number_input("Upper (m)", 0.01, 500.0, float(hi), 0.05, key=f"high_{role}")
            b1, b2, b3, b4 = st.columns(4)
            x1 = b1.number_input("x1 (px)", 0.0, float(seg.image_width), 0.0, key=f"x1_{role}")
            y1 = b2.number_input("y1 (px)", 0.0, float(seg.image_height), 0.0, key=f"y1_{role}")
            x2 = b3.number_input("x2 (px)", 0.0, float(seg.image_width),
                                 float(seg.image_width) * 0.2, key=f"x2_{role}")
            y2 = b4.number_input("y2 (px)", 0.0, float(seg.image_height),
                                 float(seg.image_height) * 0.2, key=f"y2_{role}")
            if st.button(f"Set {role} object", key=f"set_{role}"):
                if not name.strip():
                    st.error("Name the object. No size is assumed for an unnamed object.")
                elif (y2 - y1) <= 0 or (x2 - x1) <= 0:
                    st.error("The box needs a positive width and height.")
                else:
                    ref = ReferenceObject(
                        role=role, name=name.strip(), bbox=(x1, y1, x2, y2),
                        dimension_m=dim, dimension_low=min(low, dim),
                        dimension_high=max(high, dim), confidence=10.0,
                        reasoning=note or "Entered manually by the engineer.",
                        source="manual",
                    )
                    others = [r for r in (st.session_state.references or []) if r.role != role]
                    st.session_state.references = others + [ref]
                    st.session_state.geometry = None
                    st.session_state.monte_carlo = None
                    log_activity(f"Set manual {role} reference: {name}")
                    st.rerun()


def _reference_section() -> None:
    seg = st.session_state.get("segmentation")
    if seg is None:
        return
    settings = get_settings()
    client = get_llm_client()

    section(2, "Set the scale",
            "One vertical and one horizontal object of known size turn pixels into metres.")
    # A radio, not tabs: number inputs rerun the script and tab state can be lost.
    method = st.radio("Method", ["Manual", "Multimodal LLM (paper)", "Object detector"],
                      horizontal=True, key="ref_method", label_visibility="collapsed")
    if method == "Manual":
        _manual_references(seg)
    elif method == "Object detector":
        _coco_references(seg, settings)
    else:
        _llm_references(seg, client, settings)

    refs = st.session_state.get("references") or []
    if refs:
        label("Reference objects in use")
        st.dataframe(pd.DataFrame([r.to_row() for r in refs]),
                     use_container_width=True, hide_index=True)
        for r in refs:
            source(r.source, f"{r.role}: {r.name}")
            for w in r.warnings:
                st.warning(w)
        extra = [(f"{r.role}: {r.name}", r.bbox,
                  (237, 237, 237) if r.role == "vertical" else (224, 121, 107)) for r in refs]
        st.image(render_overlay(seg, extra_boxes=extra), use_container_width=True,
                 caption="Reference boxes: white = vertical, red = horizontal")


def _geometry_section() -> None:
    seg = st.session_state.get("segmentation")
    refs = st.session_state.get("references") or []
    if seg is None:
        return

    section(3, "Geometry and volume")
    formula("V<sub>d</sub> = A<sub>pixel</sub> · s<sub>v</sub> · s<sub>h</sub> · "
            "H<sub>d,ave</sub> · α")
    settings = get_settings()

    vertical = next((r for r in refs if r.role == "vertical"), None)
    horizontal = next((r for r in refs if r.role == "horizontal"), None)
    if vertical is None or horizontal is None:
        empty("Set both a vertical and a horizontal object first.")
        return

    col_a, col_b, col_c = st.columns(3)
    perspective = col_a.selectbox("Photo taken from", ["ground", "above"])
    angle = col_b.number_input("Debris angle α (°)", 1.0, 89.0,
                               float(settings.debris_deposition_angle_deg), 1.0,
                               disabled=(perspective == "above"),
                               help="The paper uses 25°.")
    col_c.number_input("Correction 1/sin α", value=round(correction_factor(perspective, angle), 4),
                       disabled=True, format="%.4f")

    if st.button("Compute", type="primary"):
        try:
            s_v = vertical_pixel_scale(vertical.dimension_m, vertical.bbox)
            s_h = horizontal_pixel_scale(horizontal.dimension_m, horizontal.bbox)
            st.session_state.geometry = compute_geometry(
                scar_bbox=seg.union_bbox(SCAR_CLASS), debris_bbox=seg.union_bbox(DEBRIS_CLASS),
                debris_area_px=seg.mask_area(DEBRIS_CLASS),
                s_v=s_v, s_h=s_h, perspective=perspective, deposition_angle_deg=angle,
            )
            st.session_state.monte_carlo = None
            log_activity("Computed landslide geometry")
        except GeometryError as exc:
            st.error(str(exc))

    geom = st.session_state.get("geometry")
    if geom is None:
        return
    stats([
        (f"{geom.scar_height_m:.1f} m", "scar height"),
        (f"{geom.scar_width_m:.1f} m", "scar width"),
        (f"{geom.debris_height_avg_m:.2f} m", "average debris depth"),
        (f"{geom.debris_volume_m3:,.0f} m³", "debris volume"),
    ])
    with st.expander("Calculation steps"):
        st.dataframe(pd.DataFrame(geom.steps()), use_container_width=True, hide_index=True)
    for w in geom.warnings:
        st.warning(w)


def _monte_carlo_section() -> None:
    geom = st.session_state.get("geometry")
    seg = st.session_state.get("segmentation")
    refs = st.session_state.get("references") or []
    if geom is None or seg is None:
        return

    section(4, "Uncertainty", "Repeat the calculation many times to get a range.")
    ensemble = st.session_state.get("llm_ensemble") or {}
    has_ensemble = bool(ensemble.get("vertical")) and bool(ensemble.get("horizontal"))
    modes = (["LLM ensemble (paper)"] if has_ensemble else []) + ["Monte Carlo"]
    mode = st.radio("Mode", modes, horizontal=True, label_visibility="collapsed")
    col_a, col_b = st.columns(2)
    n_samples = col_a.number_input("Samples", 1000, 200000,
                                   get_settings().monte_carlo_samples, 1000)
    tolerance = col_b.number_input("Box tolerance (px)", 0.0, 200.0, 10.0, 1.0,
                                   disabled=mode.startswith("LLM"))

    if st.button("Run", type="primary", key="run_mc"):
        common = dict(scar_bbox=seg.union_bbox(SCAR_CLASS),
                      debris_bbox=seg.union_bbox(DEBRIS_CLASS),
                      debris_area_px=seg.mask_area(DEBRIS_CLASS),
                      perspective=geom.perspective,
                      deposition_angle_deg=geom.deposition_angle_deg,
                      n_samples=int(n_samples))
        try:
            with st.spinner("Sampling"):
                if mode.startswith("LLM"):
                    mc = simulate_from_ensemble(ensemble["vertical"], ensemble["horizontal"],
                                                **common)
                else:
                    mc = simulate_parametric(
                        vertical_ref=next(r for r in refs if r.role == "vertical"),
                        horizontal_ref=next(r for r in refs if r.role == "horizontal"),
                        bbox_tolerance_px=float(tolerance), **common)
            st.session_state.monte_carlo = mc
            log_activity(f"Monte Carlo ({mc.mode}): {mc.n_valid:,} valid samples")
        except GeometryError as exc:
            st.error(str(exc))

    mc = st.session_state.get("monte_carlo")
    if mc is None:
        return
    source(mc.mode)
    lo, hi = mc.debris_volume.ci(mc.ci_level)
    stats([
        (f"{mc.debris_volume.median:,.0f} m³", "median volume"),
        (f"{lo:,.0f} – {hi:,.0f} m³", f"{int(mc.ci_level * 100)}% interval"),
        (f"{mc.n_valid:,}", "valid samples"),
    ])
    fig = go.Figure(go.Histogram(x=mc.debris_volume.samples, nbinsx=70,
                                 marker_color=DEBRIS, opacity=0.85))
    fig.add_vline(x=mc.debris_volume.median, line_color=TEXT, line_width=1.5,
                  annotation_text="median")
    fig.add_vline(x=lo, line_dash="dot", line_color=BODY)
    fig.add_vline(x=hi, line_dash="dot", line_color=BODY)
    fig.update_layout(title="Debris volume", xaxis_title="m³", yaxis_title="count",
                      showlegend=False)
    styled_plot(fig, height=320)
    st.caption(f"{mc.n_rejected_invalid:,} invalid and {mc.n_rejected_outlier:,} outlier "
               f"samples (beyond mean ± 3 SD) removed.")
    with st.expander("All quantities"):
        st.dataframe(pd.DataFrame(mc.summary_table()), use_container_width=True, hide_index=True)
        for note in mc.notes:
            st.caption(note)


@st.dialog("Wrong image")
def _rejected_dialog(title: str, message: str) -> None:
    st.markdown(f"**{title}**")
    st.write(message)
    if st.button("OK", type="primary"):
        st.rerun()


def render() -> None:
    rejected = st.session_state.pop("photo_rejected", None)
    if rejected:
        _rejected_dialog(*rejected)
    page_header("Step 2 of 4", "Site photograph",
                "Find the scar and debris, set the scale, estimate the debris volume.")
    _upload_section()
    _segmentation_section()
    _reference_section()
    _geometry_section()
    _monte_carlo_section()
