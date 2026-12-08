#!/usr/bin/env python3
"""Experiments 1-2: define the image subsets (fixed seeds, written once, then frozen).

Experiment 1, view count: N in {8, 16, 24, 32, 48} drawn uniformly at random without replacement
(seeds 0, 1, 2), plus all 62 images (one run).
Experiment 2, viewpoint coverage at fixed N = 16: cameras are ordered by azimuth about the robot
base z axis around the valve centre (the RGB-only axis estimate's origin, results/axis.json);
  narrow  = 16 consecutive cameras in azimuth order (3 positions: start, middle, end of the arc)
  medium  = 32 consecutive cameras, 16 of them chosen by farthest-point sampling (3 positions)
  wide    = all cameras, 16 chosen by farthest-point sampling (3 seeds)
The angular span of each subset is recorded, so coverage is reported in degrees, not only by name.
Camera positions come from the arm (T_base_camera in logs/manifest.json); no image content is used.

Usage: python scripts/experiments/make_view_subsets.py --config config.yaml [--out experiments/R01/view_subsets/subsets.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_common import load_config, path, read_json  # noqa: E402

COUNTS, SEEDS, ARC_N = [8, 16, 24, 32, 48], [0, 1, 2], 16


def fps(P, k, seed):
    """Farthest-point sampling of k rows of P (columns already scaled), random start from seed."""
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(len(P)))]
    d = np.linalg.norm(P - P[idx[0]], axis=1)
    while len(idx) < k:
        j = int(d.argmax())
        idx.append(j)
        d = np.minimum(d, np.linalg.norm(P - P[j], axis=1))
    return sorted(idx)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(a.out) if a.out else path(cfg, "results").parent / "experiments" / "R01" / "view_subsets" / "subsets.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    man = read_json(path(cfg, "manifest"))
    names = [e["image"] for e in man["images"] if e.get("T_base_camera") is not None]
    C = np.array([np.array(e["T_base_camera"])[:3, 3] for e in man["images"] if e.get("T_base_camera") is not None])
    o = np.array(read_json(path(cfg, "results") / "axis.json")["origin_ball_centre"])
    v = C - o
    az = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    el = np.degrees(np.arcsin(v[:, 2] / np.linalg.norm(v, axis=1)))
    feat = np.c_[az, el]  # degrees on both axes
    order = np.argsort(az)
    subsets = []

    def add(exp, sid, idx, **kw):
        idx = sorted(int(i) for i in idx)
        subsets.append({"experiment": exp, "id": sid, "n": len(idx), "images": [names[i] for i in idx],
                        "azimuth_span_deg": float(az[idx].max() - az[idx].min()),
                        "elevation_span_deg": float(el[idx].max() - el[idx].min()), **kw})

    for n in COUNTS:
        for s in SEEDS:
            idx = np.random.default_rng(1000 * n + s).choice(len(names), n, replace=False)
            add("view_count", f"count{n:02d}_s{s}", idx, seed=s)
    add("view_count", f"count{len(names):02d}_all", range(len(names)), seed=None)
    m = len(names)
    for pos, start in (("start", 0), ("middle", (m - ARC_N) // 2), ("end", m - ARC_N)):
        add("arc", f"arc_narrow_{pos}", order[start:start + ARC_N], arc="narrow", position=pos)
    for pos, start in (("start", 0), ("middle", (m - 2 * ARC_N) // 2), ("end", m - 2 * ARC_N)):
        win = order[start:start + 2 * ARC_N]
        add("arc", f"arc_medium_{pos}", win[fps(feat[win], ARC_N, 0)], arc="medium", position=pos)
    for s in SEEDS:
        add("arc", f"arc_wide_s{s}", fps(feat, ARC_N, s), arc="wide", seed=s)
    meta = {"session": man.get("session_tag"), "images_total": len(names), "valve_centre_source": "results/axis.json origin",
            "azimuth": "about robot base z, around the valve centre", "camera_positions": "arm T_base_camera",
            "subsets": subsets}
    json.dump(meta, open(out, "w"), indent=1)
    for s in subsets:
        print(f"{s['id']:18s} n={s['n']:2d} azimuth span {s['azimuth_span_deg']:5.0f} deg, elevation span {s['elevation_span_deg']:4.0f} deg")
    print(f"Saved {out} ({len(subsets)} subsets)")


if __name__ == "__main__":
    main()
