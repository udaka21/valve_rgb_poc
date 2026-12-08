#!/usr/bin/env python3
"""Experiment 5 (optional): rendering quality of the Gaussian splat on held-out views.

Reads the saved held-out pairs results/splat/test_*.png (left half = splat render, right half =
real photo never used in training) and computes PSNR and SSIM per view. LPIPS is computed only if
the `lpips` package and its network weights are already installed (it is never downloaded here).
This is RENDERING quality only: it says nothing about geometric accuracy or manipulation.

Usage: python scripts/experiments/splat_metrics.py --config config.yaml [--out experiments/R01/splat_metrics]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_common import load_config, path  # noqa: E402


def lpips_fn():
    try:
        import lpips  # noqa: F401
        import torch
        net = lpips.LPIPS(net="alex", verbose=False)
        return lambda a, b: float(net(torch.from_numpy(a).permute(2, 0, 1)[None] * 2 - 1,
                                      torch.from_numpy(b).permute(2, 0, 1)[None] * 2 - 1).item())
    except Exception as e:  # not installed or no weights: report, never download
        return str(e).splitlines()[0][:120]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    src = path(cfg, "results") / "splat"
    out = Path(a.out) if a.out else path(cfg, "results").parent / "experiments" / "R01" / "splat_metrics"
    out.mkdir(parents=True, exist_ok=True)
    lp = lpips_fn()
    rows = []
    for p in sorted(src.glob("test_*.png")):
        im = np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255.0
        w = im.shape[1] // 2
        render, photo = im[:, :w], im[:, w:]
        r = {"view": p.stem.replace("test_", ""),
             "psnr_db": float(peak_signal_noise_ratio(photo, render, data_range=1.0)),
             "ssim": float(structural_similarity(photo, render, channel_axis=2, data_range=1.0))}
        r["lpips_alex"] = lp(render, photo) if callable(lp) else None
        rows.append(r)
        print(f"view {r['view']}: PSNR {r['psnr_db']:.2f} dB, SSIM {r['ssim']:.3f}, LPIPS {r['lpips_alex']}")
    with open(out / "splat_metrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    ps, ss = np.array([r["psnr_db"] for r in rows]), np.array([r["ssim"] for r in rows])
    summ = {"views": len(rows), "psnr_db": {"mean": ps.mean(), "min": ps.min(), "max": ps.max()},
            "ssim": {"mean": ss.mean(), "min": ss.min(), "max": ss.max()},
            "lpips": "computed" if callable(lp) else f"not computed ({lp})",
            "note": "From 8-bit PNGs saved by gaussian_splat.py; may differ slightly from the float PSNR in logs/gate_splat.json."}
    json.dump(summ, open(out / "splat_metrics.json", "w"), indent=2, default=float)
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
