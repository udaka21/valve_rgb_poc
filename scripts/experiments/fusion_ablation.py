#!/usr/bin/env python3
"""Experiment 3: ablation of multi-view label fusion (minimum observations x vote agreement).

Reuses the per-point votes saved by semantic label fusion (results/fusion_votes.npz), so the reconstruction,
visibility test and 2D masks are identical in every setting; only the decision rule changes.
For each setting the unchanged axis-estimation and contact-candidate code is rerun.

Usage: python scripts/experiments/fusion_ablation.py --config config.yaml [--out experiments/R01/fusion_ablation]
Outputs: fusion_ablation.csv (one row per setting), fusion_ablation.json (settings and notes)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_common import evaluate_labels, load_config, path, relabel  # noqa: E402

MIN_VIEWS = [1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40]
AGREEMENT = [0.5, 0.6, 0.7, 0.8, 0.9]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(a.out) if a.out else path(cfg, "results").parent / "experiments" / "R01" / "fusion_ablation"
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(path(cfg, "results") / "fusion_votes.npz")
    xyz, votes, support = z["xyz"].astype(float), z["votes"].astype(float), z["support"]
    base = (int(cfg["fusion"]["min_views"]), float(cfg["fusion"]["min_agreement"]))
    rows = []
    for mv in MIN_VIEWS:
        for ag in AGREEMENT:
            t0 = time.time()
            labels, agr = relabel(votes, support, mv, ag)
            row = {"min_views": mv, "min_agreement": ag, "is_default": (mv, ag) == base}
            row.update(evaluate_labels(xyz, labels, agr, cfg))
            row["total_runtime_s"] = time.time() - t0
            rows.append(row)
            print(f"min_views {mv:2d} agreement {ag:.1f}: body {row['n_body']:5d} lever {row['n_lever']:5d} "
                  f"status {row['axis_status']:6s} stem {row.get('stem_err_deg', float('nan')):5.2f} deg "
                  f"line {row.get('ref_origin_to_stem_line_mm', float('nan')):5.1f} mm contacts {row.get('contacts_kept', 0)}")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "fusion_ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    json.dump({"min_views": MIN_VIEWS, "min_agreement": AGREEMENT, "default": base, "points": int(len(xyz)),
               "fixed": "reconstruction, visibility, masks, probability weighting, axis and contact parameters",
               "note": "votes are probability-weighted as in fuse_labels.py; support = number of visible views with a mask"},
              open(out / "fusion_ablation.json", "w"), indent=2)
    print(f"Saved {out / 'fusion_ablation.csv'}")


if __name__ == "__main__":
    main()
