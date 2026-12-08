#!/usr/bin/env python3
"""Geometric axis estimation: candidate rotation (stem) axis of the ball valve from the fused 3D labels.

Input: results/body.ply and results/handle.ply from semantic label fusion (metric robot-base frame required).
Fits the lever blade plane (stem direction), the body cylinder perpendicular to it (flow axis),
and the stem line through the lever pivot. Compares with the RGB-D reference pose
(reference.valve_gt, a different sensing modality) and with caliper lengths if given.

Outputs: results/axis.json, results/axis_markers.ply, results/gate4_axis.png
Usage: python scripts/estimate_axis.py --config config.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vrp.axis import AxisParams, compare_with_reference, estimate_ball_valve_axis  # noqa: E402
from vrp.config import PipelineError, load_config, main_guard, path, read_json, resolve, write_json  # noqa: E402
from vrp.io import ply_xyz, read_ply, write_ply  # noqa: E402


def read_reference(p):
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


def line_samples(p, d, half, n=60):
    return p + np.outer(np.linspace(-half, half, n), d)


def figure(out_png, body, handle, est, T_ref):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[INFO] matplotlib missing: figure skipped")
        return
    o = np.asarray(est["origin_ball_centre"])
    z = np.asarray(est["stem_axis"]["direction"])
    x = np.asarray(est["flow_axis"]["direction"])
    y = np.cross(z, x)
    F = np.stack([x, y, z])                          # base -> estimated valve frame
    tf = lambda P: (np.atleast_2d(P) - o) @ F.T * 1000.0
    B, Hh = tf(body), tf(handle)
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    views = [(0, 1, "Looking down the stem axis (x flow, y)"), (0, 2, "Side view (x flow, z stem)")]
    for k, (i, j, title) in enumerate(views):
        a = ax[k]
        a.scatter(B[:, i], B[:, j], s=1, c="#f0a000", label="body (3D labels)")
        a.scatter(Hh[:, i], Hh[:, j], s=1, c="#00a000", label="handle (3D labels)")
        piv, tip = tf(est["pivot_on_lever"])[0], tf(est["lever_tip"])[0]
        a.plot([piv[i], tip[i]], [piv[j], tip[j]], "k-", lw=1.5, label="lever line")
        if j == 2:
            a.plot([0, 0], [-40, 80], "r-", lw=2, label="estimated stem axis")
        else:
            a.plot(0, 0, "r+", ms=14, mew=2, label="estimated stem axis (into page)")
        a.plot([-60, 60], [0, 0], "b-", lw=1, label="estimated flow axis")
        if T_ref is not None:
            ro = tf(T_ref[:3, 3])[0]
            rz = T_ref[:3, 2] @ F.T
            if j == 2:
                a.plot([ro[i] - 40 * rz[i], ro[i] + 80 * rz[i]], [ro[j] - 40 * rz[j], ro[j] + 80 * rz[j]], "--", c="0.4", lw=1.5,
                       label="reference stem axis (RGB-D fit)")
            else:
                a.plot(ro[i], ro[j], "x", c="0.4", ms=10, mew=2, label="reference stem axis (RGB-D fit)")
        a.set_title(title, fontsize=10)
        a.set_xlabel("mm")
        a.set_ylabel("mm")
        a.axis("equal")
        a.grid(alpha=0.3)
    lg = ax[0].legend(fontsize=7, loc="lower left")
    for h in getattr(lg, "legend_handles", None) or getattr(lg, "legendHandles", []):
        if hasattr(h, "set_sizes"):
            h.set_sizes([25])
    fig.suptitle(f"RGB-only reconstruction: stem axis hypothesis (status: {est['status']})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    res, work = path(cfg, "results"), path(cfg, "work")
    al = read_json(work / "alignment.json")
    if al.get("frame") not in ("robot_base", "colmap_axes_metres"):
        raise PipelineError(f"Axis fitting needs metric units; alignment frame is {al.get('frame')}")
    body = ply_xyz(read_ply(res / "body.ply"))
    handle = ply_xyz(read_ply(res / "handle.ply"))
    ac = cfg.get("axis", {}) or {}
    params = AxisParams(**{k: v for k, v in ac.items() if k in AxisParams.__dataclass_fields__})
    est = estimate_ball_valve_axis(body, handle, params)
    mask = est.pop("handle_inlier_mask")

    checks = {}
    T_ref, phi = read_reference(resolve(cfg, cfg.get("reference", {}).get("valve_gt")))
    if T_ref is not None and al["frame"] == "robot_base":
        checks["vs_rgbd_reference"] = compare_with_reference(est, T_ref, phi)
        checks["vs_rgbd_reference"]["note"] = "reference = CAD fitted to fused RGB-D clouds (different modality), stated sigma in its file"
    ml = cfg.get("reference", {}).get("measured_lengths_m") or {}
    if "lever_length" in ml:
        checks["lever_length_error_m"] = est["lever_length_from_pivot_m"] - float(ml["lever_length"])
    if "body_diameter" in ml:
        checks["body_diameter_error_m"] = 2 * est["body_radius_m"] - float(ml["body_diameter"])
    est["independent_checks"] = checks
    est["frame"] = al["frame"]
    est["units"] = "m"
    est["note"] = "Geometric hypothesis from static RGB-only geometry; not motion-validated kinematics."
    write_json(res / "axis.json", est)

    o = np.asarray(est["origin_ball_centre"])
    n = np.asarray(est["stem_axis"]["direction"])
    d = np.asarray(est["flow_axis"]["direction"])
    pts = [body, handle[mask], handle[~mask], line_samples(o + 0.03 * n, n, 0.07), line_samples(o, d, 0.06)]
    cols = [(240, 160, 0), (0, 200, 0), (120, 220, 120), (255, 0, 0), (0, 0, 255)]
    write_ply(res / "axis_markers.ply", np.vstack(pts), np.vstack([np.tile(c, (len(p), 1)) for p, c in zip(pts, cols)]))
    figure(res / "gate4_axis.png", body, handle, est, T_ref if al["frame"] == "robot_base" else None)

    r = est["residuals"]
    print(f"Axis estimation ({est['status']}): stem axis through {np.round(o, 4).tolist()} m, direction {np.round(n, 3).tolist()}")
    print(f"  lever plane RMS {r['lever_plane_rms_m'] * 1000:.2f} mm ({r['lever_plane_inliers']}/{r['handle_points']} inliers); "
          f"body circle RMS {r['body_circle_rms_m'] * 1000:.2f} mm, radius {est['body_radius_m'] * 1000:.1f} mm, "
          f"coverage {r['body_coverage_deg']:.0f} deg; stem-flow gap {r['stem_to_flow_axis_gap_m'] * 1000:.1f} mm")
    span = est["lever_observed_span_m"]
    print(f"  stem position from {est['origin_method']}; lever observed {span[0] * 1000:.0f}-{span[1] * 1000:.0f} mm from the stem, "
          f"lever-to-flow angle {est['lever_to_flow_axis_angle_deg']:.1f} deg; lever-tail vs body-centre stem lines differ by "
          f"{est['stem_line_disagreement_m'] * 1000:.1f} mm")
    if "vs_rgbd_reference" in checks:
        c = checks["vs_rgbd_reference"]
        print(f"  vs RGB-D reference: stem direction {c['stem_direction_error_deg']:.1f} deg, flow axis {c['flow_axis_error_deg']:.1f} deg, "
              f"origin {c['origin_error_m'] * 1000:.1f} mm, reference origin to stem line {c['reference_origin_to_estimated_stem_line_m'] * 1000:.1f} mm")
    for w in est["reasons"]:
        print(f"  [WEAK] {w}")
    for w in est["notes"]:
        print(f"  [NOTE] {w}")
    print(f"  outputs: {res / 'axis.json'}, {res / 'gate4_axis.png'}, {res / 'axis_markers.ply'}")
    return 0 if est["status"] == "ok" else 3


if __name__ == "__main__":
    main_guard(main)
