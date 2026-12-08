"""Shared helpers for the R01 validation experiments (no new data, no robot motion).

Every experiment reuses the frozen pipeline code in scripts/vrp and changes only the one factor
under test. Outputs go to experiments/<session>/<experiment>/ and never overwrite results/.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from vrp.axis import AxisParams, compare_with_reference, estimate_ball_valve_axis  # noqa: E402
from vrp.config import PipelineError, load_config, path, read_json, resolve  # noqa: E402,F401 (re-exported for the experiment scripts)
from vrp.contacts import ContactParams, lever_candidates  # noqa: E402
from vrp.fusion import UNKNOWN  # noqa: E402


def read_reference(p):
    """T_base_valve (4x4) and handle angle (deg) from a valve_fuse_gt file; (None, None) if absent."""
    if p is None or not Path(p).is_file():
        return None, None
    T, phi = None, None
    for line in Path(p).read_text().splitlines():
        s = line.strip()
        if s.startswith("T_base_valve:"):
            T = np.array([float(x) for x in s.split(":", 1)[1].split()]).reshape(4, 4)
        elif s.startswith("handle_angle_deg:"):
            phi = float(s.split(":", 1)[1].split()[0])
    return T, phi


def relabel(votes: np.ndarray, support: np.ndarray, min_views: int, min_agreement: float):
    """Same decision rule as vrp.fusion.decide, applied to saved per-point votes."""
    total = votes.sum(1)
    best = votes.argmax(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        agreement = np.where(total > 0, votes.max(1) / np.where(total > 0, total, 1), 0.0)
    ok = (support >= min_views) & (agreement >= min_agreement)
    labels = np.where(ok, best, UNKNOWN).astype(np.int32)
    return labels, agreement.astype(np.float32)


def evaluate_labels(xyz, labels, agreement, cfg) -> dict:
    """Run axis estimation and contact-candidate generation on one labelled cloud and return a flat row.

    xyz must be metric, robot-base frame (as in results/fusion_votes.npz)."""
    row = {"n_body": int((labels == 1).sum()), "n_lever": int((labels == 2).sum()),
           "n_unknown": int((labels == UNKNOWN).sum()), "n_background": int((labels == 0).sum())}
    ac = cfg.get("axis", {}) or {}
    ap = AxisParams(**{k: v for k, v in ac.items() if k in AxisParams.__dataclass_fields__})
    t0 = time.time()
    try:
        est = estimate_ball_valve_axis(xyz[labels == 1], xyz[labels == 2], ap)
    except PipelineError as e:
        row.update({"axis_status": "failed", "axis_reasons": str(e), "axis_runtime_s": time.time() - t0})
        return row
    est.pop("handle_inlier_mask", None)
    row["axis_runtime_s"] = time.time() - t0
    r = est["residuals"]
    row.update({"axis_status": est["status"], "axis_reasons": "; ".join(est["reasons"]),
                "lever_plane_rms_mm": 1000 * r["lever_plane_rms_m"], "body_circle_rms_mm": 1000 * r["body_circle_rms_m"],
                "body_coverage_deg": r["body_coverage_deg"], "body_radius_mm": 1000 * est["body_radius_m"],
                "lever_length_mm": 1000 * est["lever_length_from_pivot_m"]})
    T_ref, phi = read_reference(resolve(cfg, (cfg.get("reference") or {}).get("valve_gt")))
    if T_ref is not None:
        c = compare_with_reference(est, T_ref, phi)
        row.update({"stem_err_deg": c["stem_direction_error_deg"], "flow_err_deg": c["flow_axis_error_deg"],
                    "origin_err_mm": 1000 * c["origin_error_m"],
                    "ref_origin_to_stem_line_mm": 1000 * c["reference_origin_to_estimated_stem_line_m"]})
    ml = (cfg.get("reference") or {}).get("measured_lengths_m") or {}
    if "lever_length" in ml:
        row["lever_length_err_mm"] = 1000 * (est["lever_length_from_pivot_m"] - float(ml["lever_length"]))
    if "body_diameter" in ml:
        row["body_diameter_err_mm"] = 1000 * (2 * est["body_radius_m"] - float(ml["body_diameter"]))
    est["units"] = "m"
    gc = cfg.get("grasp", {}) or {}
    cp = ContactParams(**{k: v for k, v in gc.items() if k in ContactParams.__dataclass_fields__})
    t0 = time.time()
    try:
        cands = lever_candidates(xyz, labels, agreement, est, cp)
        kept = [c for c in cands if c.get("rank")]
        row.update({"contacts_total": len(cands), "contacts_kept": len(kept),
                    "contact_score_mean": float(np.mean([c["score"] for c in kept])) if kept else float("nan")})
    except Exception as e:  # report, do not hide
        row.update({"contacts_total": 0, "contacts_kept": 0, "contacts_error": str(e)})
    row["contacts_runtime_s"] = time.time() - t0
    return row
