#!/usr/bin/env python3
"""Semantic label fusion: fuse the 2D body/handle masks into 3D labels on the reconstructed cloud.

Dense mode (work/dense/fused.ply): every point is projected into every registered image; only
in-image points that are visible (MVS depth map, else a point-splat z-buffer) vote. Sparse mode:
each COLMAP point votes with its own feature track only. Labels: 0 background, 1 body, 2 handle,
-1 unknown (fewer than fusion.min_views votes or agreement below fusion.min_agreement).
Images without a mask do not vote. Probabilities weight the votes if present.

Outputs (in the frame from work/alignment.json):
  results/valve_semantic.ply  all points, coloured by label, with label/support/agreement fields
  results/body.ply, handle.ply, unknown.ply
  results/fusion_votes.npz    per-point votes, support, agreement, labels
  results/gate3_overlays/     a few images with the masks and the re-projected 3D labels
  logs/gate3_fusion.json
Usage: python scripts/fuse_labels.py --config config.yaml [--mode dense|sparse]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vrp.config import PipelineError, load_config, main_guard, path, read_json, write_json  # noqa: E402
from vrp.fusion import UNKNOWN, FusionParams, MaskStore, fuse_dense, fuse_sparse  # noqa: E402
from vrp.geometry import in_image, project, voxel_downsample  # noqa: E402
from vrp.io import ply_rgb, ply_xyz, read_colmap_array, read_model_text, read_ply, write_ply  # noqa: E402

COLOURS = {0: (150, 150, 150), 1: (255, 160, 0), 2: (0, 200, 0), UNKNOWN: (220, 0, 220)}  # RGB


def overlays(out_dir, X, labels, cams, imgs, img_dir, mask_dir, k=6):
    out_dir.mkdir(parents=True, exist_ok=True)
    sel = [im for im in sorted(imgs.values(), key=lambda i: i.name)]
    sel = sel[:: max(1, len(sel) // k)][:k]
    pick = labels > 0
    for im in sel:
        img = cv2.imread(str(img_dir / im.name))
        if img is None:
            continue
        cam = cams[im.camera_id]
        m = cv2.imread(str(mask_dir / im.name), cv2.IMREAD_UNCHANGED)
        left = img.copy()
        if m is not None:
            left[m == 1] = (0.5 * left[m == 1] + (0, 80, 127)).astype(np.uint8)
            left[m == 2] = (0.5 * left[m == 2] + (0, 127, 0)).astype(np.uint8)
        right = img.copy()
        uv, z = project(X[pick], im.R(), im.tvec, cam.K())
        ok = in_image(uv, z, cam.width, cam.height)
        for (u, v), lab in zip(uv[ok].astype(int), labels[pick][ok]):
            r, g, b = COLOURS[int(lab)]
            cv2.circle(right, (u, v), 1, (b, g, r), -1)
        cv2.putText(left, "2D mask", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(right, "3D labels re-projected", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imwrite(str(out_dir / f"overlay_{Path(im.name).stem}.jpg"), np.hstack([left, right]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mode", choices=["auto", "dense", "sparse"])
    a = ap.parse_args()
    cfg = load_config(a.config)
    fc = cfg["fusion"]
    work, res, logs = path(cfg, "work"), path(cfg, "results"), path(cfg, "logs")
    al = read_json(work / "alignment.json")
    T = np.array(al["T_frame_colmap"])
    scale = al.get("scale_m_per_unit")
    mode = a.mode or fc.get("mode", "auto")
    fused = work / "dense" / "fused.ply"
    if mode == "auto":
        mode = "dense" if fused.is_file() and (work / "dense_txt" / "images.txt").is_file() else "sparse"
    params = FusionParams(
        min_views=int(fc["min_views"]), min_agreement=float(fc["min_agreement"]),
        use_probabilities=bool(fc.get("use_probabilities", True)),
        zbuffer_cell_px=int(fc.get("zbuffer_cell_px", 3)),
        depth_tol_rel=float(fc.get("depth_tolerance_rel", 0.01)),
        depth_tol_abs=float(fc.get("depth_tolerance_abs_m", 0.004)) / scale if scale else 0.0)
    masks = MaskStore(path(cfg, "masks"), path(cfg, "probs") if params.use_probabilities else None)
    t0 = time.time()
    visibility = None
    if mode == "dense":
        cams, imgs, _ = read_model_text(work / "dense_txt")
        v = read_ply(fused)
        X, rgb = ply_xyz(v), ply_rgb(v)
        if fc.get("voxel_m", 0) and scale:
            keep = voxel_downsample(X, float(fc["voxel_m"]) / scale)
            X, rgb = X[keep], (rgb[keep] if rgb is not None else None)
        dm_dir = work / "dense" / "stereo" / "depth_maps"
        depth_maps = None
        if fc.get("visibility", "auto") in ("auto", "depth_maps") and dm_dir.is_dir():
            depth_maps = {}
            for im in imgs.values():
                p = dm_dir / f"{im.name}.geometric.bin"
                if p.is_file():
                    depth_maps[im.name] = read_colmap_array(p)
            if not depth_maps:
                depth_maps = None
        if fc.get("visibility") == "depth_maps" and depth_maps is None:
            raise PipelineError(f"visibility = depth_maps but no geometric depth maps in {dm_dir}")
        visibility = "mvs_depth_maps" if depth_maps else "point_zbuffer"
        print(f"Dense fusion: {len(X)} points, {len(imgs)} images, visibility by {visibility}")
        labels, agreement, votes, counts, used = fuse_dense(X, cams, imgs, masks, params, depth_maps)
    else:
        cams, imgs, pts = read_model_text(work / "sparse_txt")
        print(f"Sparse fusion (feature tracks): {len(pts)} points, {len(imgs)} images")
        ids, X, labels, agreement, votes, counts, used = fuse_sparse(pts, cams, imgs, masks, params)
        rgb = np.array([pts[i].rgb for i in ids]).astype(np.uint8) if len(ids) else None
        visibility = "feature_tracks"
    dt = time.time() - t0

    Xf = X @ T[:3, :3].T + T[:3, 3]
    crop = cfg.get("crop", {}) or {}
    keep = np.ones(len(Xf), bool)
    if crop.get("base_min") is not None and crop.get("base_max") is not None:
        keep = np.all((Xf >= np.array(crop["base_min"])) & (Xf <= np.array(crop["base_max"])), axis=1)
    col = np.array([COLOURS[int(l)] for l in range(-1, 3)], np.uint8)[labels + 1]
    extra = {"label": labels[keep], "support": counts[keep], "agreement": agreement[keep]}
    write_ply(res / "valve_semantic.ply", Xf[keep], col[keep], extra)
    for name, lab in (("body", 1), ("handle", 2), ("unknown", UNKNOWN)):
        s = keep & (labels == lab)
        write_ply(res / f"{name}.ply", Xf[s], rgb[s] if rgb is not None else col[s])
    np.savez_compressed(res / "fusion_votes.npz", xyz=Xf[keep], labels=labels[keep], votes=votes[keep],
                        support=counts[keep], agreement=agreement[keep])
    overlays(res / "gate3_overlays", X, labels, cams, imgs, path(cfg, "images"), path(cfg, "masks"))

    L = labels[keep]
    summary = {
        "mode": mode, "visibility": visibility, "frame": al["frame"], "images_with_masks_used": used,
        "points": int(keep.sum()),
        "counts": {"background": int((L == 0).sum()), "body": int((L == 1).sum()),
                   "handle": int((L == 2).sum()), "unknown": int((L == UNKNOWN).sum())},
        "unknown_reasons": {"too_few_views": int(((counts[keep] < params.min_views)).sum()),
                            "low_agreement": int(((counts[keep] >= params.min_views) & (agreement[keep] < params.min_agreement)).sum())},
        "agreement_labelled": {f"{n}_median": float(np.median(agreement[keep][L == k])) if (L == k).any() else None
                               for n, k in (("body", 1), ("handle", 2))},
        "support_labelled_median": float(np.median(counts[keep][L >= 0])) if (L >= 0).any() else None,
        "params": {**params.__dict__, "depth_tol_abs_model_units": params.depth_tol_abs},
        "runtime_s": dt,
        "note": "Agreement is multi-view consistency of the 2D masks, not accuracy. Labels say nothing about mobility.",
    }
    write_json(logs / "gate3_fusion.json", summary)
    c = summary["counts"]
    print(f"  {summary['points']} points: body {c['body']}, handle {c['handle']}, background {c['background']}, unknown {c['unknown']} ({dt:.1f}s)")
    print(f"  median agreement body {summary['agreement_labelled']['body_median']}, handle {summary['agreement_labelled']['handle_median']}")
    print(f"  outputs in {res}; overlays in {res / 'gate3_overlays'}")
    if c["handle"] == 0 or c["body"] == 0:
        print("  [WARN] a part has no 3D points: inspect overlays; consider the manual fallback")
        return 3
    return 0


if __name__ == "__main__":
    main_guard(main)
