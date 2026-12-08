#!/usr/bin/env python3
"""Collect the actual metrics of every pipeline stage into results/metrics.json and results/metrics.md.

Only values found in the stage outputs are reported; anything missing is N/A with a reason.
Usage: python scripts/evaluate.py --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vrp.config import load_config, main_guard, path, write_json  # noqa: E402


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def fmt(v, scale=1.0, nd=1, unit=""):
    if v is None:
        return "N/A"
    return f"{v * scale:.{nd}f}{unit}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    logs, work, res = path(cfg, "logs"), path(cfg, "work"), path(cfg, "results")
    g1, g2 = load(logs / "gate1_report.json"), load(logs / "gate2_reconstruction.json")
    al, g3 = load(work / "alignment.json"), load(logs / "gate3_fusion.json")
    ax, gc = load(res / "axis.json"), load(res / "candidates.json")
    rows = []  # (group, metric, value, interpretation)
    if g1:
        rows += [("Capture", "images captured (imported)", str(g1["images"]), "RGB views"),
                 ("Capture", "robot poses / masks", f"{g1['robot_poses']} / {g1['masks']}", "metadata available")]
    if g2:
        s = g2["sparse"]
        rows += [("Reconstruction", "registered / captured", f"{s['registered_images']} / {g2['images_captured']}", "SfM reliability"),
                 ("Reconstruction", "mean reprojection error", fmt(s["mean_reprojection_error_px"], nd=3, unit=" px"), "SfM consistency"),
                 ("Reconstruction", "sparse points / median track", f"{s['points3d']} / {s['median_track_length']}", "coverage"),
                 ("Reconstruction", "dense", "fused " + str(g2["dense"].get("fused_points")) if g2["dense"].get("ok") else
                  "N/A (" + (g2["dense"].get("reason") or g2["dense"].get("error") or "not run") + ")", "MVS")]
    else:
        rows.append(("Reconstruction", "all", "N/A", "reconstruction not run"))
    kp = load(logs / "gate2_known_poses.json")
    if kp and kp.get("bundle_adjusted") and al and al.get("method") == "robot_poses":
        s2 = kp["sparse"]
        d = kp.get("dense", {})
        rows += [("Reconstruction (arm-initialised)", "method", "RGB matches triangulated from arm poses, then bundle-adjusted", "SfM alone registered too few images"),
                 ("Reconstruction (arm-initialised)", "points / images observing points", f"{s2['points3d']} / {kp['images_observing_points']} of {kp['images_with_poses']}", ""),
                 ("Reconstruction (arm-initialised)", "dense", f"fused {d.get('fused_points')}" if d.get("ok") else "N/A (" + (d.get("reason") or d.get("error") or "not run") + ")", "MVS on all posed images")]
    if al and al.get("method") == "known_robot_poses" and kp:
        s2 = kp["sparse"]
        rows += [("Reconstruction (fallback)", "method", "RGB matches triangulated with arm camera poses", "SfM registered too few images"),
                 ("Reconstruction (fallback)", "points / images observing points", f"{s2['points3d']} / {kp['images_observing_points']} of {kp['images_with_poses']}", ""),
                 ("Reconstruction (fallback)", "mean reprojection error", fmt(s2["mean_reprojection_error_px"], nd=2, unit=" px"), "includes arm pose error"),
                 ("Scale / frame", "source", "arm kinematics x hand-eye (metres, robot base)", "no independent pose check")]
    if al and al.get("method") == "robot_poses":
        rows += [("Scale / frame", "scale (m per COLMAP unit)", fmt(al["scale_m_per_unit"], nd=5), "from arm camera poses"),
                 ("Scale / frame", "camera position residual median / RMS", f"{fmt(al['position_residual_mm']['median'])} / {fmt(al['position_residual_mm']['rms'])} mm",
                  "SfM + kinematics + hand-eye" + (" (BA started from arm poses)" if al.get("note") else "")),
                 ("Scale / frame", "camera orientation residual median", fmt(al["orientation_residual_deg"]["median"], nd=2, unit=" deg"), "same")]
    if g3:
        c = g3["counts"]
        rows += [("3D labels", "body / handle / unknown / background", f"{c['body']} / {c['handle']} / {c['unknown']} / {c['background']}", g3["mode"] + ", " + g3["visibility"]),
                 ("3D labels", "median agreement body / handle", f"{fmt(g3['agreement_labelled']['body_median'], nd=2)} / {fmt(g3['agreement_labelled']['handle_median'], nd=2)}",
                  "multi-view consistency, not accuracy"),
                 ("3D labels", "2D IoU vs hand labels", "N/A", "no independent hand-labelled masks yet")]
    if ax:
        r = ax["residuals"]
        rows += [("Axis", "status", ax["status"], "; ".join(ax["reasons"]) or "all checks passed"),
                 ("Axis", "lever plane RMS / body circle RMS", f"{fmt(r['lever_plane_rms_m'], 1000, 2)} / {fmt(r['body_circle_rms_m'], 1000, 2)} mm", "fit quality"),
                 ("Axis", "body coverage / stem-flow gap", f"{r['body_coverage_deg']:.0f} deg / {fmt(r['stem_to_flow_axis_gap_m'], 1000)} mm", "geometry support"),
                 ("Axis", "stem position method", ax.get("origin_method", "N/A"), "; ".join(ax.get("notes", [])) or ""),
                 ("Axis", "lever observed from stem", f"{fmt(ax['lever_observed_span_m'][0], 1000, 0)}-{fmt(ax['lever_observed_span_m'][1], 1000, 0)} mm"
                  if ax.get("lever_observed_span_m") else "N/A", "catalogue D = 100 mm (TK-25A)")]
        ref = ax.get("independent_checks", {}).get("vs_rgbd_reference")
        if ref:
            rows += [("Axis vs RGB-D reference", "stem direction error", fmt(ref["stem_direction_error_deg"], unit=" deg"), "different modality"),
                     ("Axis vs RGB-D reference", "reference origin to stem line", fmt(ref["reference_origin_to_estimated_stem_line_m"], 1000, unit=" mm"), "axis position"),
                     ("Axis vs RGB-D reference", "flow axis error / origin error", f"{fmt(ref['flow_axis_error_deg'], unit=' deg')} / {fmt(ref['origin_error_m'], 1000, unit=' mm')}", "")]
        else:
            rows.append(("Axis vs RGB-D reference", "all", "N/A", "no reference file"))
        for k, lab in (("lever_length_error_m", "lever length error vs reference length"),
                       ("body_diameter_error_m", "body diameter error vs reference length")):
            v = ax.get("independent_checks", {}).get(k)
            rows.append(("Independent lengths", lab, fmt(v, 1000, unit=" mm"),
                         "reference.measured_lengths_m (catalogue/caliper)" if v is not None else "not given"))
    if gc:
        cs = gc["candidates"]
        kept = [c for c in cs if c.get("rank")]
        rows += [("Contacts", "positions / kept / rejected", f"{len(cs)} / {len(kept)} / {len(cs) - len(kept)}", "geometry only"),
                 ("Contacts", "collision / IK checks", "unchecked / unchecked", "no gripper model or IK used"),
                 ("Contacts", "real grasp success", "N/A", "no physical trials")]
    runt = {}
    if g2:
        runt.update({f"colmap_{k}": v for k, v in g2.get("timings_s", {}).items()})
    if g3:
        runt["label_fusion"] = g3.get("runtime_s")
    write_json(res / "metrics.json", {"rows": [dict(zip(("group", "metric", "value", "interpretation"), r)) for r in rows],
                                      "runtimes_s": runt})
    md = ["| Group | Metric | Value | Interpretation |", "|---|---|---|---|"] + [f"| {a_} | {b} | {c} | {d} |" for a_, b, c, d in rows]
    if runt:
        md += ["", "Runtimes (s): " + ", ".join(f"{k} {v:.1f}" for k, v in runt.items() if v is not None)]
    (res / "metrics.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nSaved {res / 'metrics.json'} and {res / 'metrics.md'}")


if __name__ == "__main__":
    main_guard(main)
