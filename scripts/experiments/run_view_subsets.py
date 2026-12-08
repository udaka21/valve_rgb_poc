#!/usr/bin/env python3
"""Experiments 1-2 runner: rerun the full RGB-only pipeline on each frozen image subset.

Runs on the machine with the CUDA COLMAP build. Nothing here moves the robot or captures data, and
the original R01 outputs (results/, work/, logs/) are never written: every subset gets its own
folder runs/exp_views/<subset id>/ with its own images (copies), manifest, config, work, results
and logs. Every stage that the main R01 run used is repeated with the same settings
(COLMAP profile low_texture, as recorded in logs/gate2_reconstruction.json; fusion, axis and
contact parameters from config.yaml). Failures are recorded, never skipped silently.

Usage (from the valve_rgb_poc folder, in the project's .venv):
  python scripts/experiments/run_view_subsets.py                 # all 25 subsets, seed 0 first
  python scripts/experiments/run_view_subsets.py --only count08  # subsets whose id contains count08
  python scripts/experiments/run_view_subsets.py --dry-run       # list what would run
  python scripts/experiments/run_view_subsets.py --poses arm     # same subsets, camera poses from the arm
Rerunning skips subsets already in the table; --redo reruns them.
Output: experiments/R01/view_subsets/runs.csv (one row per subset; appended as each finishes)
        runs/exp_views/<id>/ (full outputs of each run, for inspection)
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
from exp_common import load_config, path, resolve  # noqa: E402

STEPS = {
    # camera poses estimated by COLMAP SfM, then a similarity alignment to the arm (the R01 main result)
    "sfm": [("colmap", "run_colmap.py", ["--force", "--profile", "{profile}"]),
            ("align", "align_to_robot.py", []),
            ("fuse", "fuse_labels.py", []),
            ("axis", "estimate_axis.py", []),
            ("contacts", "grasp_candidates.py", [])],
    # camera poses from the arm (the pipeline's documented fallback): features and matches from COLMAP,
    # triangulation at the arm poses, bundle adjustment, alignment back to the arm, dense MVS on all images
    "arm": [("colmap", "run_colmap.py", ["--force", "--profile", "{profile}", "--sparse-only"]),
            ("known_poses", "triangulate_known_poses.py", ["--even-if-sfm-ok", "--dense", "on"]),
            ("fuse", "fuse_labels.py", []),
            ("axis", "estimate_axis.py", []),
            ("contacts", "grasp_candidates.py", [])]}


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def priority(s):
    # seed 0 / first position of every condition first, so partial runs already cover every condition
    rank = {None: 0, 0: 0, 1: 1, 2: 2}.get(s.get("seed"), 0)
    rank = {"start": 0, "middle": 1, "end": 2}.get(s.get("position"), rank)
    return (rank, s["experiment"] != "view_count", s["n"])


def make_run_dir(base_cfg_path, cfg, s, root):
    d = root / s["id"]
    if d.exists():
        shutil.rmtree(d)
    (d / "images").mkdir(parents=True)
    (d / "logs").mkdir()
    src_img = path(cfg, "images")
    for name in s["images"]:
        shutil.copy2(src_img / name, d / "images" / name)
    man = json.loads(path(cfg, "manifest").read_text())
    keep = set(s["images"])
    man["images"] = [e for e in man["images"] if e["image"] in keep]
    man["subset"] = {k: v for k, v in s.items() if k != "images"}
    (d / "logs" / "manifest.json").write_text(json.dumps(man, indent=1))
    c = yaml.safe_load(Path(base_cfg_path).read_text())
    c["paths"].update({"images": "images", "masks": str(path(cfg, "masks")), "probs": str(path(cfg, "probs")),
                       "manifest": "logs/manifest.json", "work": "work", "results": "results", "logs": "logs"})
    c["dataset"]["source_session"] = str(resolve(cfg, cfg["dataset"]["source_session"]))
    c["reference"]["valve_gt"] = str(resolve(cfg, cfg["reference"]["valve_gt"]))
    c["colmap"]["binary"] = str(cfg["colmap"]["binary"])
    (d / "config.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    return d


def collect(d, s, steps, cad_rc):
    row = {k: v for k, v in s.items() if k not in ("images",)}
    row.update(steps)
    g2, al = load(d / "logs" / "gate2_reconstruction.json"), load(d / "work" / "alignment.json")
    gk = load(d / "logs" / "gate2_known_poses.json")
    g3, ax = load(d / "logs" / "gate3_fusion.json"), load(d / "results" / "axis.json")
    gc, cad = load(d / "results" / "candidates.json"), load(d / "results" / "cad" / "cad_accuracy.json")
    if g2:
        sp = g2.get("sparse", {})
        row.update({"registered": sp.get("registered_images"), "reproj_px": sp.get("mean_reprojection_error_px"),
                    "sparse_points": sp.get("points3d"), "dense_ok": g2.get("dense", {}).get("ok"),
                    "dense_points": g2.get("dense", {}).get("fused_points"),
                    "t_patch_match_s": g2.get("timings_s", {}).get("patch_match_stereo"),
                    "t_colmap_total_s": sum(g2.get("timings_s", {}).values())})
    if gk:  # arm-pose mode: every image with an arm pose is used; dense comes from the fallback
        row.update({"sfm_registered": row.get("registered"), "registered": gk.get("images_with_poses"),
                    "images_observing_points": gk.get("images_observing_points"),
                    "sparse_points": (gk.get("sparse") or {}).get("points3d"),
                    "dense_ok": (gk.get("dense") or {}).get("ok"), "dense_points": (gk.get("dense") or {}).get("fused_points"),
                    "t_known_poses_total_s": gk.get("runtime_s")})
    if al:
        row.update({"align_inliers": al.get("inliers"), "align_cameras": al.get("cameras_used"),
                    "align_median_mm": (al.get("position_residual_mm") or {}).get("median"),
                    "align_rms_mm": (al.get("position_residual_mm") or {}).get("rms"),
                    "align_rot_median_deg": (al.get("orientation_residual_deg") or {}).get("median")})
    if g3:
        row.update({f"n_{k}": v for k, v in g3["counts"].items()})
        row["t_fusion_s"] = g3.get("runtime_s")
    if ax:
        r, chk = ax.get("residuals", {}), ax.get("independent_checks", {})
        ref = chk.get("vs_rgbd_reference", {})
        row.update({"axis_status": ax.get("status"), "axis_reasons": "; ".join(ax.get("reasons", [])),
                    "lever_plane_rms_mm": 1000 * r.get("lever_plane_rms_m", float("nan")),
                    "body_circle_rms_mm": 1000 * r.get("body_circle_rms_m", float("nan")),
                    "body_coverage_deg": r.get("body_coverage_deg"),
                    "stem_err_deg": ref.get("stem_direction_error_deg"), "flow_err_deg": ref.get("flow_axis_error_deg"),
                    "origin_err_mm": 1000 * ref["origin_error_m"] if "origin_error_m" in ref else None,
                    "ref_origin_to_stem_line_mm": 1000 * ref["reference_origin_to_estimated_stem_line_m"]
                    if "reference_origin_to_estimated_stem_line_m" in ref else None,
                    "lever_length_err_mm": 1000 * chk["lever_length_error_m"] if "lever_length_error_m" in chk else None,
                    "body_diameter_err_mm": 1000 * chk["body_diameter_error_m"] if "body_diameter_error_m" in chk else None})
    elif "axis_status" not in row:
        row["axis_status"] = "not_run"
    if gc:
        row["contacts_kept"] = sum(1 for c in gc["candidates"] if c.get("rank"))
    if cad:
        A = cad["A_at_reference_pose"]
        row.update({"cad_body_median_mm": A["accuracy_body"].get("median_mm"),
                    "cad_lever_median_mm": A["accuracy_lever"].get("median_mm"),
                    "cad_all_p90_mm": A["accuracy_body_and_lever"].get("p90_mm"),
                    "cad_completeness_body_5mm": A["completeness_body"]["share_le_5mm"],
                    "cad_completeness_lever_5mm": A["completeness_lever"]["share_le_5mm"]})
    row["cad_exit"] = cad_rc
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "config.yaml"))
    ap.add_argument("--subsets", default=str(REPO / "experiments" / "R01" / "view_subsets" / "subsets.json"))
    ap.add_argument("--profile", default="low_texture", help="COLMAP profile; R01's recorded run used low_texture")
    ap.add_argument("--poses", choices=["sfm", "arm"], default="sfm",
                    help="sfm: COLMAP estimates camera poses (R01 main result); arm: camera poses from the arm "
                         "(documented fallback). Each writes its own table and run folders.")
    ap.add_argument("--only", default=None)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    subsets = json.loads(Path(a.subsets).read_text())["subsets"]
    if a.only:
        subsets = [s for s in subsets if a.only in s["id"]]
    subsets.sort(key=priority)
    root = REPO / "runs" / ("exp_views" if a.poses == "sfm" else "exp_views_arm")
    table = Path(a.subsets).parent / ("runs.csv" if a.poses == "sfm" else "runs_arm.csv")
    done = set()
    if table.is_file() and not a.redo:
        done = {r["id"] for r in csv.DictReader(open(table))}
    todo = [s for s in subsets if s["id"] not in done]
    print(f"{len(todo)} subsets to run ({len(done)} already in {table}); outputs in {root}")
    if a.dry_run:
        for s in todo:
            print(f"  {s['id']:18s} n={s['n']:2d}")
        return
    py = sys.executable
    rows_existing = list(csv.DictReader(open(table))) if table.is_file() and not a.redo else []
    for i, s in enumerate(todo, 1):
        print(f"\n=== [{i}/{len(todo)}] {s['id']} ({s['n']} images) ===", flush=True)
        d = make_run_dir(a.config, cfg, s, root)
        steps, ok = {}, True
        for name, script, args in STEPS[a.poses]:
            if not ok:
                steps[f"exit_{name}"], steps[f"t_{name}_s"] = "skipped", None
                continue
            cmd = [py, str(REPO / "scripts" / script), "--config", str(d / "config.yaml")] + [x.format(profile=a.profile) for x in args]
            t0 = time.time()
            with open(d / "logs" / f"step_{name}.log", "w") as log:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
            steps[f"exit_{name}"], steps[f"t_{name}_s"] = rc, round(time.time() - t0, 1)
            print(f"  {name:8s} exit {rc} ({steps[f't_{name}_s']} s)", flush=True)
            ok = rc in (0, 3)
            if a.poses == "arm" and name == "colmap":
                ok = (d / "work" / "database.db").is_file()  # the fallback needs only the features and matches
        cad_rc = None
        if ok:
            cad_rc = subprocess.run([py, str(HERE / "cad_accuracy.py"), "--config", str(d / "config.yaml"),
                                     "--out", str(d / "results" / "cad")], stdout=subprocess.DEVNULL,
                                    stderr=subprocess.STDOUT).returncode
        row = collect(d, s, steps, cad_rc)
        row["completed"] = ok
        row["poses"] = a.poses
        rows_existing = [r for r in rows_existing if r["id"] != s["id"]] + [row]
        keys = list(dict.fromkeys(k for r in rows_existing for k in r))
        with open(table, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows_existing)
        print(f"  -> registered {row.get('registered')}, axis {row.get('axis_status')}, "
              f"stem {row.get('stem_err_deg')}, line {row.get('ref_origin_to_stem_line_mm')} mm", flush=True)
    print(f"\nTable: {table}\nNext: python scripts/experiments/summarise_view_subsets.py")


if __name__ == "__main__":
    main()
