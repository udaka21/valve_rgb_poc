#!/usr/bin/env python3
"""3D reconstruction and metric alignment (step 2): metric scale and robot base frame for the RGB-only model.

COLMAP's model has an arbitrary scale and frame. Each image's camera centre C_i = -R_i^T t_i is
matched to the camera position recorded by the arm (T_base_camera, from JACO kinematics and the
hand-eye calibration). A robust similarity transform X_base = s R X_colmap + t is fitted
(Umeyama + RANSAC). No valve dimension is used, so valve lengths remain independent checks.

Reports the position residual per camera (mm) and the orientation residual (deg) between the
aligned COLMAP camera rotation and the arm's camera rotation: these combine SfM, kinematics and
hand-eye errors. Writes work/alignment.json and results/sparse_base.ply (and dense_base.ply).
With alignment.method manual_scale, only a scale is applied and units are metres in COLMAP axes.

Usage: python scripts/align_to_robot.py --config config.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vrp.config import PipelineError, load_config, main_guard, path, read_json, resolve, write_json  # noqa: E402
from vrp.geometry import rotation_angle_deg, umeyama_ransac  # noqa: E402
from vrp.io import ply_rgb, ply_xyz, read_model_text, read_ply, write_ply  # noqa: E402


def read_valve_gt(p: Path):
    if p is None or not p.is_file():
        return None
    for line in p.read_text().splitlines():
        if line.strip().startswith("T_base_valve:"):
            v = [float(x) for x in line.split(":", 1)[1].split()]
            return np.array(v).reshape(4, 4)
    return None


def apply(T, X):
    return X @ T[:3, :3].T + T[:3, 3]


def crop_mask(cfg, Xb):
    c = cfg.get("crop", {}) or {}
    if c.get("base_min") is None or c.get("base_max") is None:
        return np.ones(len(Xb), bool)
    lo, hi = np.array(c["base_min"], float), np.array(c["base_max"], float)
    return np.all((Xb >= lo) & (Xb <= hi), axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    work, res = path(cfg, "work"), path(cfg, "results")
    res.mkdir(parents=True, exist_ok=True)
    if (work / "sparse_txt" / "SOURCE_known_robot_poses").exists():
        raise PipelineError("work/sparse_txt was triangulated with the arm poses (triangulate_known_poses.py): it is "
                            "already in the robot frame and work/alignment.json is written. Skip this step.")
    cams, imgs, pts = read_model_text(work / "sparse_txt")
    man = read_json(path(cfg, "manifest"))
    by_name = {e["image"]: e for e in man["images"]}
    al = cfg["alignment"]
    method = al.get("method", "robot_poses")
    report = {"method": method}
    if (work / "sparse_txt" / "SOURCE_robot_init_bundle_adjusted").exists():
        report["note"] = ("model poses were initialised from the arm and refined by bundle adjustment: the residuals "
                          "show how far the images moved the cameras, not a fully independent SfM check")

    if method == "robot_poses":
        names, src, dst, Rc, Rb = [], [], [], [], []
        for im in imgs.values():
            e = by_name.get(im.name)
            if e is None or e.get("T_base_camera") is None:
                continue
            T = np.array(e["T_base_camera"])
            names.append(im.name)
            src.append(im.center())
            dst.append(T[:3, 3])
            Rc.append(im.R().T)          # camera -> COLMAP world
            Rb.append(T[:3, :3])         # camera -> base
        src, dst = np.array(src), np.array(dst)
        if len(src) < 3:
            raise PipelineError(f"Only {len(src)} registered images have robot poses; use alignment.method manual_scale")
        s, R, t, inl = umeyama_ransac(src, dst, float(al.get("ransac_threshold_m", 0.01)))
        resid = np.linalg.norm(src @ (s * R).T + t - dst, axis=1) * 1000
        rot = np.array([rotation_angle_deg(R @ rc, rb) for rc, rb in zip(Rc, Rb)])
        T_sim = np.eye(4)
        T_sim[:3, :3] = s * R
        T_sim[:3, 3] = t
        frame = "robot_base"
        report.update({
            "cameras_used": len(src), "inliers": int(inl.sum()),
            "scale_m_per_unit": float(s),
            "position_residual_mm": {"median": float(np.median(resid[inl])), "rms": float(np.sqrt((resid[inl] ** 2).mean())),
                                     "max_inlier": float(resid[inl].max()), "max_all": float(resid.max())},
            "orientation_residual_deg": {"median": float(np.median(rot[inl])), "max_inlier": float(rot[inl].max())},
            "outliers": [n for n, k in zip(names, inl) if not k],
            "per_camera": [{"image": n, "pos_mm": float(r), "rot_deg": float(q), "inlier": bool(k)}
                           for n, r, q, k in zip(names, resid, rot, inl)],
        })
        print(f"Alignment to robot base: {inl.sum()}/{len(src)} cameras inliers, scale {s:.5f} m/unit")
        print(f"  camera position residual: median {report['position_residual_mm']['median']:.1f} mm, "
              f"RMS {report['position_residual_mm']['rms']:.1f} mm, max {report['position_residual_mm']['max_inlier']:.1f} mm")
        print(f"  camera orientation residual: median {report['orientation_residual_deg']['median']:.2f} deg, "
              f"max {report['orientation_residual_deg']['max_inlier']:.2f} deg")
        if report["outliers"]:
            print(f"  [WARN] outlier cameras: {report['outliers']}")
    elif method == "manual_scale":
        s = al.get("manual_scale")
        if not s:
            raise PipelineError("alignment.manual_scale is not set (metres per COLMAP unit from a measured reference)")
        T_sim = np.eye(4) * float(s)
        T_sim[3, 3] = 1
        frame = "colmap_axes_metres"
        report["scale_m_per_unit"] = float(s)
    elif method == "none":
        T_sim = np.eye(4)
        frame = "colmap_arbitrary_units"
        report["scale_m_per_unit"] = None
        print("[WARN] no scale: units are arbitrary; metric reach and clearance must not be computed")
    else:
        raise PipelineError(f"Unknown alignment.method {method}")

    report.update({"frame": frame, "T_frame_colmap": T_sim.tolist(),
                   "convention": "X_frame = T_frame_colmap[:3,:3] @ X_colmap + T_frame_colmap[:3,3]"})

    X = np.array([p.xyz for p in pts.values()])
    rgb = np.array([p.rgb for p in pts.values()]).astype(np.uint8)
    Xb = apply(T_sim, X)
    keep = crop_mask(cfg, Xb)
    write_ply(res / "sparse_base.ply", Xb[keep], rgb[keep])
    report["sparse_points_written"] = int(keep.sum())
    fused = work / "dense" / "fused.ply"
    if fused.is_file():
        v = read_ply(fused)
        Xd = apply(T_sim, ply_xyz(v))
        kd = crop_mask(cfg, Xd)
        rgbd = ply_rgb(v)
        write_ply(res / "dense_base.ply", Xd[kd], None if rgbd is None else rgbd[kd])
        report["dense_points_written"] = int(kd.sum())

    gt = read_valve_gt(resolve(cfg, cfg.get("reference", {}).get("valve_gt")))
    if gt is not None and frame == "robot_base":
        d = np.linalg.norm(Xb - gt[:3, 3], axis=1)
        report["sanity_points_within_5cm_of_reference_valve_origin"] = int((d < 0.05).sum())
        print(f"  sanity: {int((d < 0.05).sum())} sparse points within 5 cm of the reference valve origin")
    write_json(work / "alignment.json", report)
    print(f"Wrote {work / 'alignment.json'} and {res / 'sparse_base.ply'}")


if __name__ == "__main__":
    main_guard(main)
