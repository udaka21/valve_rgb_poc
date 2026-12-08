#!/usr/bin/env python3
"""Data preparation (step 1): import one Valve_Pipeline capture session as the RGB-only reconstruction input.

Reads (read only) <session>/capture_*/{color.png, mask_body.png, mask_handle.png,
prob_body.tiff, prob_handle.tiff, metadata.json} and <session>/pose_log.csv, and writes:
  images/000001.png ...        raw colour images (byte copies, never the enhanced image)
  static_masks/000001.png ...  labels 0 background / 1 body / 2 handle (masks Valve_Pipeline saved)
  static_masks/probs/*.npz     body/handle probabilities (float16)
  logs/manifest.json           capture id, timestamp, intrinsics, T_base_camera, flags per image
Depth is never copied: reconstruction input is RGB only.

Usage: python scripts/import_captures.py --config config.yaml [--session DIR] [--force]
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vrp.config import PipelineError, load_config, main_guard, path, resolve, write_json  # noqa: E402
from vrp.io import qvec_to_rotmat  # noqa: E402


def read_pose_log(session: Path) -> dict[str, dict]:
    p = session / "pose_log.csv"
    if not p.is_file():
        print(f"[WARN] {p} not found: no robot poses, alignment will need a manual scale")
        return {}
    with open(p, newline="") as f:
        return {r["capture_id"]: r for r in csv.DictReader(f)}


def t_base_camera(row: dict):
    try:
        if row.get("robot_valid", "0") != "1":
            return None
        t = [float(row[f"cam_base_t{a}_m"]) for a in "xyz"]
        q = [float(row[f"cam_base_q{a}"]) for a in "wxyz"]
    except (KeyError, ValueError):
        return None
    T = np.eye(4)
    T[:3, :3] = qvec_to_rotmat(q)
    T[:3, 3] = t
    return T


def label_mask(cap: Path, shape):
    mb, mh = cap / "mask_body.png", cap / "mask_handle.png"
    if not (mb.is_file() and mh.is_file()):
        return None, None
    body = cv2.imread(str(mb), cv2.IMREAD_GRAYSCALE)
    handle = cv2.imread(str(mh), cv2.IMREAD_GRAYSCALE)
    if body is None or handle is None or body.shape != shape or handle.shape != shape:
        raise PipelineError(f"Mask size does not match the colour image in {cap}")
    probs = None
    pb, ph = cap / "prob_body.tiff", cap / "prob_handle.tiff"
    if pb.is_file() and ph.is_file():
        b = cv2.imread(str(pb), cv2.IMREAD_UNCHANGED)
        h = cv2.imread(str(ph), cv2.IMREAD_UNCHANGED)
        if b is not None and h is not None and b.shape == shape and h.shape == shape:
            probs = (b.astype(np.float32), h.astype(np.float32))
    lab = np.zeros(shape, np.uint8)
    lab[body > 0] = 1
    both = (body > 0) & (handle > 0)
    lab[handle > 0] = 2
    if both.any() and probs is not None:  # overlap: keep the more probable part
        lab[both & (probs[0] > probs[1])] = 1
    return lab, probs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--session", help="override dataset.source_session")
    ap.add_argument("--force", action="store_true", help="replace existing images/masks")
    a = ap.parse_args()
    cfg = load_config(a.config)
    session = resolve(cfg, a.session or cfg["dataset"]["source_session"])
    if not session or not session.is_dir():
        raise PipelineError(f"Capture session folder not found: {session}")
    caps = sorted(d for d in session.iterdir() if d.is_dir() and d.name.startswith("capture_"))
    if not caps:
        raise PipelineError(f"No capture_* folders in {session}")

    img_dir, mask_dir, prob_dir = path(cfg, "images"), path(cfg, "masks"), path(cfg, "probs")
    existing = [p for p in img_dir.glob("*.png")] if img_dir.is_dir() else []
    if existing and not a.force:
        raise PipelineError(f"{img_dir} already has {len(existing)} images. Use --force to replace them.")
    for d in (img_dir, mask_dir, prob_dir):
        if d.is_dir() and a.force:
            for p in list(d.glob("*.png")) + list(d.glob("*.npz")):
                p.unlink()
        d.mkdir(parents=True, exist_ok=True)

    poses = read_pose_log(session)
    skip_moving = cfg["dataset"].get("skip_robot_moving", True)
    min_px = int(cfg["dataset"].get("min_seg_pixels", 0))
    from vrp.config import read_json
    entries, skipped, intr_ref = [], [], None
    for cap in caps:
        color = cap / "color.png"
        meta_p = cap / "metadata.json"
        if not color.is_file() or not meta_p.is_file():
            skipped.append((cap.name, "missing color.png or metadata.json"))
            continue
        meta = read_json(meta_p)
        row = poses.get(cap.name, {})
        if skip_moving and row.get("robot_moving") == "1":
            skipped.append((cap.name, "robot_moving = 1"))
            continue
        seg = meta.get("segmentation", {})
        if seg.get("body_px", 0) + seg.get("handle_px", 0) < min_px:
            skipped.append((cap.name, "segmentation below min_seg_pixels"))
            continue
        if meta.get("camera", {}).get("has_depth") is False:
            raise PipelineError(f"{cap.name} has no depth stream: it was probably taken with a USB webcam "
                                "(valve_pipeline --camera auto falls back to USB). Recapture with --camera realsense.")
        intr = meta["camera"]["intrinsics"]
        key = tuple(round(intr[k], 4) for k in ("fx", "fy", "ppx", "ppy", "width", "height"))
        if intr_ref is None:
            intr_ref = key
        elif key != intr_ref:
            raise PipelineError(f"{cap.name} has different intrinsics {key} vs {intr_ref}; "
                                "one shared PINHOLE camera needs one stream setting")
        img = cv2.imread(str(color), cv2.IMREAD_COLOR)
        if img is None:
            skipped.append((cap.name, "unreadable color.png"))
            continue
        name = f"{len(entries) + 1:06d}.png"
        shutil.copyfile(color, img_dir / name)
        lab, probs = label_mask(cap, img.shape[:2])
        if lab is not None:
            cv2.imwrite(str(mask_dir / name), lab)
        if probs is not None:
            np.savez_compressed(prob_dir / f"{Path(name).stem}.npz",
                                body=probs[0].astype(np.float16), handle=probs[1].astype(np.float16))
        T = t_base_camera(row) if row else None
        entries.append({
            "image": name, "capture_id": cap.name,
            "timestamp_ms": meta["camera"].get("timestamp_ms"),
            "width": img.shape[1], "height": img.shape[0],
            "enhancement_applied": meta.get("enhancement", {}).get("applied"),
            "detected": meta.get("detection", {}).get("detected"),
            "mask": lab is not None, "probabilities": probs is not None,
            "body_px": seg.get("body_px"), "handle_px": seg.get("handle_px"),
            "T_base_camera": T.tolist() if T is not None else None,
            "robot_moving": row.get("robot_moving"),
        })
    if not entries:
        raise PipelineError("No usable captures were imported")
    fx, fy, cx, cy, w, h = intr_ref
    manifest = {
        "source_session": str(session),
        "session_tag": poses[next(iter(poses))].get("session_tag") if poses else None,
        "camera": {"model": "PINHOLE", "width": int(w), "height": int(h),
                   "params": [fx, fy, cx, cy], "distortion": "none stored by Valve_Pipeline (assumed zero)"},
        "pose_convention": "T_base_camera maps colour-optical-frame points to the robot base frame (metres)",
        "images": entries,
        "skipped": [{"capture_id": c, "reason": r} for c, r in skipped],
    }
    write_json(path(cfg, "manifest"), manifest)
    n_pose = sum(e["T_base_camera"] is not None for e in entries)
    n_mask = sum(e["mask"] for e in entries)
    print(f"Imported {len(entries)} images from {session.name} ({len(skipped)} skipped)")
    print(f"  camera PINHOLE {int(w)}x{int(h)} fx={fx} fy={fy} cx={cx} cy={cy}")
    print(f"  robot poses: {n_pose}/{len(entries)}   masks: {n_mask}/{len(entries)}")
    for c, r in skipped:
        print(f"  skipped {c}: {r}")
    print(f"  manifest: {path(cfg, 'manifest')}")


if __name__ == "__main__":
    main_guard(main)
