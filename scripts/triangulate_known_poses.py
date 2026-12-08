#!/usr/bin/env python3
"""Alternative reconstruction initialised with robot-arm poses (fallback when SfM fails, e.g. low texture):
triangulate RGB feature matches with the camera poses recorded by the arm instead of poses estimated by COLMAP.

Uses the COLMAP database from run_colmap.py (features and matches of the RGB images), writes a
model whose camera poses are T_base_camera from the manifest (JACO kinematics x hand-eye), and runs
`colmap point_triangulator`. Reconstruction input stays RGB only (no depth); the poses come from the
arm, so accuracy is bounded by the hand-eye/kinematics error (~3-5 mm), and there is no independent
pose check (the SfM-vs-arm residual of align_to_robot.py does not exist here).

Outputs: work/known/ (input model), work/tri/ (triangulated), work/sparse_txt/ (replaced; the SfM
result is kept in work/sparse_txt_sfm/), work/alignment.json (identity, frame robot_base),
results/sparse_base.ply, logs/gate2_known_poses.json
By default the arm poses are then refined by bundle adjustment (intrinsics fixed) and the result is
aligned back to the arm poses with align_to_robot.py, whose residuals then show how far the images
moved the cameras. With a CUDA build of COLMAP, dense MVS runs on all posed images.
Usage: python3 scripts/triangulate_known_poses.py --config config.yaml [--no-bundle-adjust] [--dense on|off]
Then run fuse_labels.py, estimate_axis.py, grasp_candidates.py, evaluate.py.
"""
from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_colmap import model_stats, pick, run  # noqa: E402
from vrp.config import PipelineError, load_config, main_guard, path, read_json, write_json  # noqa: E402
from vrp.io import Camera, Image, read_model_text, rotmat_to_qvec, write_model_text, write_ply  # noqa: E402


def run_dense(binary, cfg, model, work, logs):
    """COLMAP MVS on `model`: undistort, PatchMatch (geometric consistency), fusion."""
    dd = work / "dense"
    if dd.exists():
        shutil.rmtree(dd)
    out = {"attempted": True}
    try:
        und = ["--image_path", str(path(cfg, "images")), "--input_path", str(model), "--output_path", str(dd),
               "--output_type", "COLMAP"]
        if pick(binary, "image_undistorter", "max_image_size"):
            und += ["--max_image_size", str(int(cfg["colmap"].get("max_image_size", 640)))]
        run(binary, "image_undistorter", und, logs, "k3_undistort")
        run(binary, "patch_match_stereo", ["--workspace_path", str(dd), "--workspace_format", "COLMAP",
                                           "--PatchMatchStereo.geom_consistency", "true"], logs, "k4_patchmatch")
        run(binary, "stereo_fusion", ["--workspace_path", str(dd), "--workspace_format", "COLMAP",
                                      "--input_type", "geometric", "--output_path", str(dd / "fused.ply")], logs, "k5_fusion")
        dt = work / "dense_txt"
        if dt.exists():
            shutil.rmtree(dt)
        dt.mkdir()
        run(binary, "model_converter", ["--input_path", str(dd / "sparse"), "--output_path", str(dt), "--output_type", "TXT"],
            logs, "k6_convert_dense")
        from vrp.io import read_ply
        out.update({"ok": True, "fused_points": len(read_ply(dd / "fused.ply")["x"])})
        print(f"Dense: fused.ply with {out['fused_points']} points")
    except PipelineError as e:
        out.update({"ok": False, "error": str(e).splitlines()[0]})
        print(f"  [WARN] dense failed; the sparse result is kept. {str(e).splitlines()[0]}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--max-reproj-px", type=float, default=10.0,
                    help="triangulation/filter reprojection limit; arm pose error of ~4 mm / 0.4 deg is ~5 px at 0.45 m")
    ap.add_argument("--no-bundle-adjust", action="store_true",
                    help="keep the arm poses exactly (default: refine them with bundle adjustment, intrinsics fixed)")
    ap.add_argument("--even-if-sfm-ok", action="store_true",
                    help="run even when run_colmap.py registered >= 60%% of the images (normally not needed)")
    ap.add_argument("--dense", choices=["auto", "on", "off"], default="auto",
                    help="dense MVS on the result (auto = if COLMAP has CUDA)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    binary = cfg["colmap"].get("binary", "colmap")
    if shutil.which(binary) is None:
        raise PipelineError(f"'{binary}' not found")
    work, logs, res = path(cfg, "work"), path(cfg, "logs"), path(cfg, "results")
    g2 = logs / "gate2_reconstruction.json"
    if g2.is_file() and not a.even_if_sfm_ok:
        r = read_json(g2)
        if r["sparse"]["registered_images"] >= 0.6 * r["images_captured"]:
            print(f"SfM already registered {r['sparse']['registered_images']}/{r['images_captured']} images: the fallback "
                  "is not needed (use --even-if-sfm-ok to force it). Running align_to_robot.py instead.")
            import subprocess
            rr = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "align_to_robot.py"), "--config", a.config])
            return rr.returncode
    db = work / "database.db"
    if not db.is_file():
        raise PipelineError(f"{db} not found: run run_colmap.py first (it extracts and matches the features)")
    man = read_json(path(cfg, "manifest"))
    poses = {e["image"]: e["T_base_camera"] for e in man["images"]}

    con = sqlite3.connect(str(db))
    rows = con.execute("SELECT image_id, name, camera_id FROM images").fetchall()
    cams_db = con.execute("SELECT camera_id, width, height FROM cameras").fetchall()
    n_matched = con.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows > 0").fetchone()[0]
    con.close()
    if len(cams_db) != 1:
        raise PipelineError(f"Expected one shared camera in the database, found {len(cams_db)}")
    cam_id, w, h = cams_db[0]
    cameras = {cam_id: Camera(cam_id, "PINHOLE", int(w), int(h), np.array(man["camera"]["params"], float))}
    images, missing = {}, []
    for image_id, name, cid in rows:
        T = poses.get(name)
        if T is None:
            missing.append(name)
            continue
        T = np.array(T)
        R_cw = T[:3, :3].T                       # base -> camera
        t_cw = -R_cw @ T[:3, 3]
        images[image_id] = Image(image_id, rotmat_to_qvec(R_cw), t_cw, cid, name)
    if len(images) < 3:
        raise PipelineError(f"Only {len(images)} images have arm poses")
    known = work / "known"
    if known.exists():
        shutil.rmtree(known)
    write_model_text(known, cameras, images, {})
    tri = work / "tri"
    if tri.exists():
        shutil.rmtree(tri)
    tri.mkdir(parents=True)

    args = ["--database_path", str(db), "--image_path", str(path(cfg, "images")),
            "--input_path", str(known), "--output_path", str(tri)]
    relaxed = {}
    for opt in ("Mapper.filter_max_reproj_error", "Mapper.tri_complete_max_reproj_error",
                "Mapper.tri_merge_max_reproj_error", "Mapper.tri_create_max_angle_error"):
        if pick(binary, "point_triangulator", opt):
            val = str(a.max_reproj_px) if "reproj" in opt else "4"
            args += [f"--{opt}", val]
            relaxed[opt] = val
    for opt in ("Mapper.ba_refine_focal_length", "Mapper.ba_refine_principal_point", "Mapper.ba_refine_extra_params"):
        if pick(binary, "point_triangulator", opt):
            args += [f"--{opt}", "0"]
    if pick(binary, "point_triangulator", "refine_intrinsics"):
        args += ["--refine_intrinsics", "0"]
    print(f"Triangulating with arm poses: {len(images)} images, {n_matched} verified image pairs in the database")
    dt = run(binary, "point_triangulator", args, logs, "k1_point_triangulator")

    model = tri
    ba = not a.no_bundle_adjust
    if ba:
        tri_ba = work / "tri_ba"
        if tri_ba.exists():
            shutil.rmtree(tri_ba)
        tri_ba.mkdir()
        bargs = ["--input_path", str(tri), "--output_path", str(tri_ba)]
        for opt in ("BundleAdjustment.refine_focal_length", "BundleAdjustment.refine_principal_point",
                    "BundleAdjustment.refine_extra_params"):
            if pick(binary, "bundle_adjuster", opt):
                bargs += [f"--{opt}", "0"]
        print("Bundle adjustment initialised from the arm poses (intrinsics fixed)")
        run(binary, "bundle_adjuster", bargs, logs, "k1b_bundle_adjuster")
        model = tri_ba

    if (work / "sparse_txt").exists() and not (work / "sparse_txt" / "SOURCE_known_robot_poses").exists() \
            and not (work / "sparse_txt" / "SOURCE_robot_init_bundle_adjusted").exists():
        if (work / "sparse_txt_sfm").exists():
            shutil.rmtree(work / "sparse_txt_sfm")
        shutil.copytree(work / "sparse_txt", work / "sparse_txt_sfm")
    out_txt = work / "sparse_txt"
    if out_txt.exists():
        shutil.rmtree(out_txt)
    out_txt.mkdir()
    run(binary, "model_converter", ["--input_path", str(model), "--output_path", str(out_txt), "--output_type", "TXT"],
        logs, "k2_convert")
    if not ba:
        (out_txt / "SOURCE_known_robot_poses").write_text("camera poses from the arm; do not run align_to_robot.py\n")
    else:
        (out_txt / "SOURCE_robot_init_bundle_adjusted").write_text("poses initialised from the arm, refined by BA\n")
    stats = model_stats(out_txt)
    _, imgs2, pts = read_model_text(out_txt)
    used = sum(1 for im in imgs2.values() if (im.point3d_ids >= 0).any())
    print(f"Triangulated {stats['points3d']} points; {used}/{len(images)} images observe at least one point; "
          f"mean reprojection error {stats['mean_reprojection_error_px'] or 0:.2f} px, median track {stats['median_track_length']}")

    if not ba:
        al = {"method": "known_robot_poses", "frame": "robot_base", "scale_m_per_unit": 1.0,
              "T_frame_colmap": np.eye(4).tolist(),
              "convention": "model is already in the robot base frame (metres): poses from the arm",
              "note": "No independent pose check: camera poses are the arm's (kinematics x hand-eye), not estimated from images."}
        write_json(work / "alignment.json", al)
        X = np.array([p.xyz for p in pts.values()]) if pts else np.zeros((0, 3))
        rgb = np.array([p.rgb for p in pts.values()]).astype(np.uint8) if pts else None
        write_ply(res / "sparse_base.ply", X, rgb)
    else:
        import subprocess
        print("Aligning the bundle-adjusted model to the arm poses (residual = how far the images moved the cameras)")
        r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "align_to_robot.py"), "--config", a.config])
        if r.returncode not in (0, 3):
            raise PipelineError("align_to_robot.py failed on the bundle-adjusted model")

    dense = {"attempted": False}
    hv = __import__("subprocess").run([binary, "help"], capture_output=True, text=True)
    has_cuda = "with CUDA" in (hv.stdout + hv.stderr) and "without CUDA" not in (hv.stdout + hv.stderr)
    if a.dense == "on" or (a.dense == "auto" and has_cuda):
        dense = run_dense(binary, cfg, model, work, logs)
    else:
        dense["reason"] = "COLMAP without CUDA" if not has_cuda else "dense off"
        print(f"Dense skipped: {dense['reason']}")
    report = {"method": "known_robot_poses", "bundle_adjusted": ba, "dense": dense, "images_with_poses": len(images), "images_without_pose": missing,
              "images_observing_points": used, "verified_pairs": n_matched, "relaxed_options": relaxed,
              "sparse": {k: v for k, v in stats.items() if k not in ("registered_names", "cameras")},
              "runtime_s": dt, "sfm_result_kept_in": str(work / "sparse_txt_sfm")}
    write_json(logs / "gate2_known_poses.json", report)
    print("Next: fuse_labels.py, estimate_axis.py, grasp_candidates.py, evaluate.py  (alignment is already done)")
    if stats["points3d"] < 200:
        print("  [WARN] few points: the axis fit may be weak")
        return 3
    return 0


if __name__ == "__main__":
    main_guard(main)
