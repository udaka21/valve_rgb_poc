#!/usr/bin/env python3
"""Data preparation (step 2): check the imported images before reconstruction.

Checks image count and size, sharpness (variance of the Laplacian), near-duplicate views
(robot camera poses, else image thumbnails), feature overlap with the nearest view (ORB matches),
and metadata (intrinsics, robot poses, masks). Writes:
  results/gate1_montage.jpg            thumbnails with index, sharpness and mask outline
  results/gate1_camera_positions.png   robot camera positions (top and side views), if poses exist
  logs/gate1_report.json
Exit code 0 = pass, 3 = pass with warnings, 2 = fail.

Usage: python scripts/check_images.py --config config.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vrp.config import PipelineError, load_config, main_guard, path, read_json, write_json  # noqa: E402
from vrp.geometry import rotation_angle_deg  # noqa: E402

MIN_IMAGES, TARGET_MIN, TARGET_MAX = 15, 40, 60


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def orb_matches(orb, matcher, a, b):
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return 0
    good = 0
    for m in matcher.knnMatch(da, db, k=2):
        if len(m) == 2 and m[0].distance < 0.75 * m[1].distance:
            good += 1
    return good


def montage(imgs, labels, masks, cols=10, tw=160):
    th = int(tw * imgs[0].shape[0] / imgs[0].shape[1])
    rows = (len(imgs) + cols - 1) // cols
    out = np.full((rows * (th + 18), cols * tw, 3), 255, np.uint8)
    for i, (im, lab, m) in enumerate(zip(imgs, labels, masks)):
        t = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        if m is not None:
            mm = cv2.resize(m, (tw, th), interpolation=cv2.INTER_NEAREST)
            for val, col in ((1, (0, 200, 255)), (2, (0, 255, 0))):
                cnts, _ = cv2.findContours((mm == val).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(t, cnts, -1, col, 1)
        r, c = divmod(i, cols)
        y, x = r * (th + 18), c * tw
        out[y:y + th, x:x + tw] = t
        cv2.putText(out, lab, (x + 2, y + th + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def plot_positions(centres, flags, out_png):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[INFO] matplotlib missing: camera position plot skipped")
        return False
    C = np.asarray(centres)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    for k, (i, j, name) in enumerate(((0, 1, "top view (x-y)"), (0, 2, "side view (x-z)"))):
        ax[k].scatter(C[~flags, i], C[~flags, j], s=14, c="tab:blue", label="ok")
        if flags.any():
            ax[k].scatter(C[flags, i], C[flags, j], s=18, c="tab:red", label="flagged")
        for n, p in enumerate(C):
            ax[k].annotate(str(n + 1), (p[i], p[j]), fontsize=6)
        ax[k].set_title(f"Camera centres, robot base frame, {name}")
        ax[k].set_xlabel("xyz"[i] + " (m)")
        ax[k].set_ylabel("xyz"[j] + " (m)")
        ax[k].axis("equal")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--blur-ratio", type=float, default=0.35, help="flag if sharpness < ratio x median")
    ap.add_argument("--dup-mm", type=float, default=5.0)
    ap.add_argument("--dup-deg", type=float, default=2.0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    man = read_json(path(cfg, "manifest"))
    img_dir, mask_dir = path(cfg, "images"), path(cfg, "masks")
    entries = man["images"]
    warnings, fails = [], []

    imgs, grays, masks = [], [], []
    for e in entries:
        im = cv2.imread(str(img_dir / e["image"]))
        if im is None:
            raise PipelineError(f"Cannot read {img_dir / e['image']}")
        imgs.append(im)
        grays.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        mp = mask_dir / e["image"]
        masks.append(cv2.imread(str(mp), cv2.IMREAD_UNCHANGED) if mp.is_file() else None)
    n = len(imgs)
    sizes = {im.shape[:2] for im in imgs}
    if len(sizes) != 1:
        fails.append(f"mixed image sizes {sizes}")
    if n < MIN_IMAGES:
        fails.append(f"only {n} images (< {MIN_IMAGES})")
    elif not TARGET_MIN <= n <= TARGET_MAX:
        warnings.append(f"{n} images (plan: {TARGET_MIN}-{TARGET_MAX}); fine for SfM, exhaustive matching just takes longer")

    sharp = np.array([sharpness(g) for g in grays])
    med = float(np.median(sharp))
    blurry = sharp < a.blur_ratio * med

    # Near-duplicates and nearest neighbours: robot poses if present, else thumbnails.
    T = [np.array(e["T_base_camera"]) if e["T_base_camera"] else None for e in entries]
    have_pose = all(t is not None for t in T)
    dup = np.zeros(n, bool)
    nn = np.full(n, -1)
    if have_pose:
        C = np.array([t[:3, 3] for t in T])
        D = np.linalg.norm(C[:, None] - C[None], axis=2)
        np.fill_diagonal(D, np.inf)
        nn = D.argmin(1)
        for i in range(n):
            j = nn[i]
            if D[i, j] * 1000 < a.dup_mm and rotation_angle_deg(T[i][:3, :3], T[j][:3, :3]) < a.dup_deg and i > j:
                dup[i] = True
        spread = C.max(0) - C.min(0)
    else:
        warnings.append("not every image has a robot pose: alignment to the robot frame will use fewer cameras")
        th = np.array([cv2.resize(g, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() for g in grays])
        D = np.abs(th[:, None] - th[None]).mean(2)
        np.fill_diagonal(D, np.inf)
        nn = D.argmin(1)
        dup = np.array([D[i, nn[i]] < 2.0 and i > nn[i] for i in range(n)])
        spread = None

    orb = cv2.ORB_create(2000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = np.array([orb_matches(orb, matcher, grays[i], grays[nn[i]]) for i in range(n)])
    weak = matches < 60

    n_mask = sum(m is not None for m in masks)
    if n_mask == 0:
        warnings.append("no masks: 3D labels will need the manual fallback")
    if blurry.any():
        warnings.append(f"{int(blurry.sum())} images below {a.blur_ratio} x median sharpness: {[entries[i]['image'] for i in np.nonzero(blurry)[0]]}")
    if dup.any():
        warnings.append(f"{int(dup.sum())} near-duplicate views (harmless for SfM, add no coverage)")
    if weak.any():
        warnings.append(f"{int(weak.sum())} images with < 60 ORB matches to their nearest view: {[entries[i]['image'] for i in np.nonzero(weak)[0]]}")
    if any(e.get("enhancement_applied") for e in entries):
        warnings.append("some captures were dark enough for LIME; the raw image is used, check exposure")

    labels = [f"{i + 1} s{sharp[i]:.0f} m{matches[i]}" + (" B" if blurry[i] else "") + (" D" if dup[i] else "") for i in range(n)]
    res = path(cfg, "results")
    res.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(res / "gate1_montage.jpg"), montage(imgs, labels, masks), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if have_pose:
        plot_positions(C, blurry | dup | weak, res / "gate1_camera_positions.png")

    report = {
        "images": n, "size": list(next(iter(sizes))[::-1]) if len(sizes) == 1 else None,
        "camera": man["camera"], "robot_poses": int(sum(t is not None for t in T)), "masks": n_mask,
        "sharpness": {"median": med, "min": float(sharp.min()), "flagged": int(blurry.sum())},
        "near_duplicates": int(dup.sum()),
        "orb_matches_to_nearest": {"median": float(np.median(matches)), "min": int(matches.min()), "weak": int(weak.sum())},
        "camera_spread_m": spread.tolist() if spread is not None else None,
        "per_image": [{"image": entries[i]["image"], "sharpness": float(sharp[i]), "nearest": int(nn[i]) + 1,
                       "orb_matches": int(matches[i]), "blurry": bool(blurry[i]), "duplicate": bool(dup[i])} for i in range(n)],
        "warnings": warnings, "failures": fails,
        "note": "No reference length is stored: metric scale comes from the robot camera poses (alignment.method).",
    }
    write_json(path(cfg, "logs") / "gate1_report.json", report)
    print(f"Image check: {n} images {report['size']}, robot poses {report['robot_poses']}/{n}, masks {n_mask}/{n}")
    print(f"  sharpness median {med:.0f} (min {sharp.min():.0f}), ORB matches to nearest view median {np.median(matches):.0f} (min {matches.min()})")
    if spread is not None:
        print(f"  camera spread in base frame: {np.round(spread, 3).tolist()} m")
    for w in warnings:
        print(f"  [WARN] {w}")
    for f in fails:
        print(f"  [FAIL] {f}")
    print(f"  montage: {res / 'gate1_montage.jpg'}")
    if fails:
        return 2
    return 3 if warnings else 0


if __name__ == "__main__":
    main_guard(main)
