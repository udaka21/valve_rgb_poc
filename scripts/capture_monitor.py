#!/usr/bin/env python3
"""Live coverage check while capturing a session with valve_pipeline (read only, never moves the arm).

Run it in a second terminal during the capture. It reads <session>/pose_log.csv and the capture
folders and shows, around the valve:
  - a coverage grid (azimuth sectors x elevation bands) with the number of good views per cell
  - views to retake (robot moving, blurry), near-duplicates, distance outside the plan
  - large angular gaps between neighbouring views (weak overlap for SfM)
  - a READY line once the plan is met
The valve position comes from --valve-gt if given, else from the point closest to all camera
viewing axes (the detector keeps the valve near the image centre).

Usage: python3 scripts/capture_monitor.py --session ../Valve_Pipeline/realsense_captures/R01 --watch 3
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vrp.config import PipelineError, load_config, main_guard, resolve  # noqa: E402
from vrp.io import qvec_to_rotmat  # noqa: E402

AZ_BINS = 12                               # 30 deg sectors
EL_BANDS = [(-90, 10, "low"), (10, 35, "mid"), (35, 90, "high")]
PLAN = {"min_views": 40, "max_views": 60, "dist": (0.35, 0.55), "max_gap_deg": 20.0, "min_band_views": 10}


def read_pose_log(session: Path):
    p = session / "pose_log.csv"
    if not p.is_file():
        return []
    text = p.read_text(errors="replace")
    lines = text.splitlines()
    if len(lines) > 1 and not text.endswith("\n"):
        lines = lines[:-1]                 # the program may be writing the last line right now
    return list(csv.DictReader(io.StringIO("\n".join(lines))))


def camera_pose(row):
    try:
        if row.get("robot_valid", "1") != "1":
            return None
        C = np.array([float(row[f"cam_base_t{a}_m"]) for a in "xyz"])
        R = qvec_to_rotmat([float(row[f"cam_base_q{a}"]) for a in "wxyz"])
        return C, R
    except (KeyError, ValueError, TypeError):
        return None


def closest_point_to_lines(C, D):
    """Least-squares point nearest to the lines C_i + s D_i (unit D_i)."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c, d in zip(C, D):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c
    return np.linalg.lstsq(A, b, rcond=None)[0]


def read_valve_gt(p):
    if not p or not Path(p).is_file():
        return None
    for line in Path(p).read_text().splitlines():
        if line.strip().startswith("T_base_valve:"):
            return np.array([float(x) for x in line.split(":", 1)[1].split()]).reshape(4, 4)[:3, 3]
    return None


def sharpness(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if g is None else float(cv2.Laplacian(g, cv2.CV_64F).var())


def analyse(session: Path, valve_gt, sharp_cache: dict):
    rows = read_pose_log(session)
    dirs = {d.name: d for d in session.glob("capture_*") if d.is_dir()} if session.is_dir() else {}
    views, retake = [], []
    for r in rows:
        cid = r.get("capture_id", "")
        pose = camera_pose(r)
        if r.get("robot_moving") == "1":
            retake.append((cid, "robot moving during capture"))
            continue
        if pose is None:
            retake.append((cid, "no valid robot pose"))
            continue
        s = None
        if cid in dirs:
            if cid not in sharp_cache:
                sharp_cache[cid] = sharpness(dirs[cid] / "color.png")
            s = sharp_cache[cid]
        views.append({"id": cid, "C": pose[0], "R": pose[1], "sharp": s})
    if len(views) < 3:
        return {"rows": len(rows), "views": views, "retake": retake, "valve": None}
    C = np.array([v["C"] for v in views])
    D = np.array([v["R"][:, 2] for v in views])            # camera viewing direction in base
    valve = valve_gt if valve_gt is not None else closest_point_to_lines(C, D)
    sh = np.array([v["sharp"] for v in views if v["sharp"] is not None])
    med = float(np.median(sh)) if len(sh) else None
    for v in views:
        rel = v["C"] - valve
        v["dist"] = float(np.linalg.norm(rel))
        v["az"] = float(np.degrees(np.arctan2(rel[1], rel[0])) % 360)
        v["el"] = float(np.degrees(np.arcsin(np.clip(rel[2] / v["dist"], -1, 1))))
        v["dir"] = rel / v["dist"]
        v["blurry"] = med is not None and v["sharp"] is not None and v["sharp"] < 0.35 * med
        # How far is the valve from the image centre? (detector should keep it near the middle)
        pc = v["R"].T @ (valve - v["C"])
        v["off_centre_deg"] = float(np.degrees(np.arctan2(np.linalg.norm(pc[:2]), pc[2])))
    good = [v for v in views if not v["blurry"]]
    U = np.array([v["dir"] for v in good]) if good else np.zeros((0, 3))
    for i, v in enumerate(good):
        if len(good) < 2:
            v["nn_deg"] = None
            continue
        c = np.clip(U @ U[i], -1, 1)
        c[i] = -2
        j = int(np.argmax(c))
        v["nn_deg"] = float(np.degrees(np.arccos(c[j])))
        v["dup"] = v["nn_deg"] < 3.0 and abs(v["dist"] - good[j]["dist"]) < 0.02 and i > j
    return {"rows": len(rows), "views": views, "good": good, "retake": retake, "valve": valve,
            "valve_source": "reference file" if valve_gt is not None else "camera axes intersection",
            "sharp_median": med}


def grid_text(good):
    counts = np.zeros((len(EL_BANDS), AZ_BINS), int)
    for v in good:
        a = int(v["az"] // (360 / AZ_BINS)) % AZ_BINS
        for k, (lo, hi, _) in enumerate(EL_BANDS):
            if lo <= v["el"] < hi:
                counts[k, a] += 1
    lines = ["  elevation \\ azimuth  " + " ".join(f"{int(i * 360 / AZ_BINS):>4d}" for i in range(AZ_BINS))]
    for k in range(len(EL_BANDS) - 1, -1, -1):
        lo, hi, name = EL_BANDS[k]
        cells = " ".join(f"{c:>4d}" if c else "   ." for c in counts[k])
        lines.append(f"  {name:>4s} ({lo:>3d}..{hi:>2d} deg)  {cells}")
    occ = counts.sum(0) > 0
    gaps = []
    for k in range(len(EL_BANDS)):
        for a in range(AZ_BINS):
            if counts[k, a] == 0 and (counts[k, (a - 1) % AZ_BINS] or counts[k, (a + 1) % AZ_BINS] or
                                      (k > 0 and counts[k - 1, a]) or (k + 1 < len(EL_BANDS) and counts[k + 1, a])):
                gaps.append(f"{EL_BANDS[k][2]} band, azimuth {int(a * 360 / AZ_BINS)}-{int((a + 1) * 360 / AZ_BINS)} deg")
    return lines, counts, occ, gaps


def report(res, session: Path) -> tuple[str, bool]:
    out = [f"Session {session}  ({time.strftime('%H:%M:%S')})"]
    if res["valve"] is None:
        out.append(f"  {res['rows']} rows in pose_log.csv, {len(res['views'])} usable views: need 3 to locate the valve")
        for cid, why in res["retake"]:
            out.append(f"  RETAKE {cid}: {why}")
        return "\n".join(out), False
    good = res["good"]
    out.append(f"  valve at {np.round(res['valve'], 3).tolist()} m (base frame, from {res['valve_source']}; approximate, for coverage only)")
    lines, counts, occ, gaps = grid_text(good)
    out.append(f"  good views: {len(good)}  (plan {PLAN['min_views']}-{PLAN['max_views']})")
    out += lines
    dists = np.array([v["dist"] for v in good]) if good else np.zeros(0)
    nn = np.array([v["nn_deg"] for v in good if v.get("nn_deg") is not None])
    span = int(occ.sum()) * 360 // AZ_BINS
    out.append(f"  distance {dists.min():.2f}-{dists.max():.2f} m (plan {PLAN['dist'][0]}-{PLAN['dist'][1]})" if len(dists) else "")
    if len(nn):
        out.append(f"  angle to nearest view: median {np.median(nn):.0f} deg, max {nn.max():.0f} deg (keep <= {PLAN['max_gap_deg']:.0f})")
    warn = []
    for cid, why in res["retake"]:
        warn.append(f"  skipped {cid}: {why} (retake that viewpoint if it matters)")
    for v in res["views"]:
        if v.get("blurry"):
            warn.append(f"  skipped {v['id']}: blurry (sharpness {v['sharp']:.0f} vs median {res['sharp_median']:.0f}); retake it")
    for v in good:
        if v.get("nn_deg") is not None and v["nn_deg"] > PLAN["max_gap_deg"]:
            warn.append(f"  gap: {v['id']} is {v['nn_deg']:.0f} deg from its nearest view: add a view in between")
    far = [v for v in good if not PLAN["dist"][0] <= v["dist"] <= PLAN["dist"][1]]
    if far:
        warn.append(f"  note: {len(far)} views outside {PLAN['dist'][0]}-{PLAN['dist'][1]} m (fine if the valve is sharp and whole)")
    dup = [v for v in good if v.get("dup")]
    if dup:
        warn.append(f"  note: {len(dup)} near-duplicate views (harmless, add no coverage)")
    off = [v for v in good if v["off_centre_deg"] > 20]
    if off:
        warn.append(f"  note: {len(off)} views with the valve > 20 deg off the image centre (check the valve is fully in frame)")
    out += warn[:20] + ([f"  ... {len(warn) - 20} more"] if len(warn) > 20 else [])
    if gaps:
        out.append("  empty cells next to covered ones (fill if the arm can reach safely):")
        out += [f"    - {g}" for g in gaps[:8]]
    bands_ok = sum(counts[k].sum() >= PLAN["min_band_views"] for k in range(len(EL_BANDS))) >= 2
    ready = (len(good) >= PLAN["min_views"] and bands_ok and span >= 120 and
             (len(nn) == 0 or nn.max() <= PLAN["max_gap_deg"]))
    todo = []
    if len(good) < PLAN["min_views"]:
        todo.append(f"{PLAN['min_views'] - len(good)} more good views")
    if not bands_ok:
        todo.append(f">= {PLAN['min_band_views']} views in at least two elevation bands")
    if span < 120:
        todo.append(f"wider azimuth coverage (now {span} deg, aim >= 120)")
    if len(nn) and nn.max() > PLAN["max_gap_deg"]:
        todo.append("fill the large angular gaps")
    out.append("  READY: plan met. Quit valve_pipeline (Q) and run valve_fuse_gt." if ready else "  TO DO: " + "; ".join(todo))
    return "\n".join(o for o in out if o is not None), ready


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--session", help="capture folder (default: dataset.source_session in the config)")
    ap.add_argument("--valve-gt", help="optional reference file for the valve position")
    ap.add_argument("--watch", type=float, default=0, help="refresh every N seconds (0 = once)")
    a = ap.parse_args()
    cfg = load_config(a.config) if Path(a.config).is_file() else {"_root": os.getcwd(), "dataset": {}}
    session = resolve(cfg, a.session or cfg["dataset"].get("source_session"))
    if session is None:
        raise PipelineError("Give --session")
    valve_gt = read_valve_gt(a.valve_gt)
    cache = {}
    while True:
        res = analyse(session, valve_gt, cache)
        text, ready = report(res, session)
        if a.watch:
            print("\033[2J\033[H", end="")
        print(text, flush=True)
        if not a.watch:
            return 0 if ready else 3
        try:
            time.sleep(a.watch)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    main_guard(main)
