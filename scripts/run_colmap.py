#!/usr/bin/env python3
"""3D reconstruction and metric alignment (step 1): RGB-only reconstruction with COLMAP (sparse SfM, then dense MVS if CUDA is available).

The camera is one shared PINHOLE camera with the RealSense colour intrinsics from the manifest,
kept fixed by default, so masks and images stay on the same pixel grid. Option names are checked
against the installed COLMAP's own help, so the script adapts to 3.x/4.x renames instead of
assuming flags. Each command's output goes to logs/colmap_<step>.log.

Outputs: work/database.db, work/sparse/<k>/, work/sparse_txt/ (selected model, text),
         work/dense/ (if dense ran: fused.ply, stereo/depth_maps, sparse/), work/dense_txt/,
         logs/gate2_reconstruction.json
Usage: python scripts/run_colmap.py --config config.yaml [--force] [--sparse-only]
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vrp.config import PipelineError, load_config, main_guard, path, read_json, write_json  # noqa: E402
from vrp.io import read_model_text  # noqa: E402

_help_cache: dict[str, str] = {}


def colmap_help(binary: str, cmd: str) -> str:
    if cmd not in _help_cache:
        r = subprocess.run([binary, cmd, "-h"], capture_output=True, text=True)
        _help_cache[cmd] = r.stdout + r.stderr
    return _help_cache[cmd]


def pick(binary: str, cmd: str, *candidates: str) -> str | None:
    """First option name the installed COLMAP accepts for this command, else None."""
    h = colmap_help(binary, cmd)
    for c in candidates:
        if re.search(r"--" + re.escape(c) + r"\b", h):
            return c
    return None


PROFILES = {
    # Low-texture scenes (plain boards, white paper): more and steadier SIFT features, guided matching,
    # and a mapper that accepts a weaker initial pair. Option names are checked against the installed
    # COLMAP's help; unknown ones are skipped with a warning.
    "low_texture": {
        "feature_extractor": {"SiftExtraction.first_octave": "-1", "SiftExtraction.peak_threshold": "0.004",
                              "SiftExtraction.max_num_features": "16384", "SiftExtraction.domain_size_pooling": "1",
                              "SiftExtraction.estimate_affine_shape": "1"},
        "matcher": {"SiftMatching.guided_matching": "1", "SiftMatching.max_num_matches": "32768"},
        "mapper": {"Mapper.init_min_num_inliers": "50", "Mapper.abs_pose_min_num_inliers": "15",
                   "Mapper.init_min_tri_angle": "8", "Mapper.abs_pose_min_inlier_ratio": "0.15"},
    },
}


def profile_args(binary: str, cmd: str, opts: dict, applied: dict) -> list[str]:
    out = []
    for name, val in opts.items():
        new = name.replace("SiftExtraction.", "FeatureExtraction.").replace("SiftMatching.", "FeatureMatching.")
        found = pick(binary, cmd, name, new)
        if found:
            out += [f"--{found}", str(val)]
            applied[found] = str(val)
        else:
            print(f"  [WARN] colmap {cmd} has no option {name}; skipped")
    return out


def run(binary: str, cmd: str, args: list[str], log_dir: Path, step: str) -> float:
    full = [binary, cmd] + args
    log = log_dir / f"colmap_{step}.log"
    print(f"$ {' '.join(full)}")
    t0 = time.time()
    with open(log, "w") as f:
        f.write("$ " + " ".join(full) + "\n")
        f.flush()
        p = subprocess.run(full, stdout=f, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if p.returncode != 0:
        tail = log.read_text().splitlines()[-15:]
        raise PipelineError(f"colmap {cmd} failed (exit {p.returncode}) after {dt:.0f}s. Last lines of {log}:\n  "
                            + "\n  ".join(tail))
    print(f"  ok in {dt:.1f}s (log {log.name})")
    return dt


def model_stats(txt_dir: Path) -> dict:
    cams, imgs, pts = read_model_text(txt_dir)
    errs = np.array([p.error for p in pts.values()]) if pts else np.zeros(0)
    tracks = np.array([len(p.image_ids) for p in pts.values()]) if pts else np.zeros(0)
    return {"registered_images": len(imgs), "points3d": len(pts),
            "mean_reprojection_error_px": float(errs.mean()) if len(errs) else None,
            "median_track_length": float(np.median(tracks)) if len(tracks) else None,
            "mean_track_length": float(tracks.mean()) if len(tracks) else None,
            "cameras": {c.id: {"model": c.model, "size": [c.width, c.height], "params": c.params.tolist()} for c in cams.values()},
            "registered_names": sorted(im.name for im in imgs.values())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--force", action="store_true", help="delete previous work/ outputs and start fresh")
    ap.add_argument("--sparse-only", action="store_true")
    ap.add_argument("--profile", choices=["default", "low_texture"], help="override colmap.profile in the config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    cc = cfg["colmap"]
    binary = cc.get("binary", "colmap")
    if shutil.which(binary) is None:
        raise PipelineError(f"'{binary}' not found. Check the COLMAP installation first (bash scripts/audit_env.sh) "
                            "(check apt-cache policy colmap; ask before installing).")
    man = read_json(path(cfg, "manifest"))
    img_dir, work, logs = path(cfg, "images"), path(cfg, "work"), path(cfg, "logs")
    logs.mkdir(parents=True, exist_ok=True)
    db = work / "database.db"
    if db.exists():
        if not a.force:
            raise PipelineError(f"{db} exists. Use --force for a fresh reconstruction (old work/ outputs are deleted).")
        for sub in ("database.db", "sparse", "sparse_txt", "dense", "dense_txt"):
            q = work / sub
            if q.is_dir():
                shutil.rmtree(q)
            elif q.exists():
                q.unlink()
    (work / "sparse").mkdir(parents=True, exist_ok=True)

    hv = subprocess.run([binary, "help"], capture_output=True, text=True)
    head = [l.strip() for l in (hv.stdout + hv.stderr).strip().splitlines()[:3] if l.strip()]
    # COLMAP prints the CUDA flag on the line after the version, e.g.
    # "COLMAP 3.9.1 -- ..." / "(Commit Unknown on Unknown without CUDA)"
    version_line = " ".join(head[:2]) if head else "unknown"
    has_cuda = "with CUDA" in version_line and "without CUDA" not in version_line
    use_gpu = {"auto": has_cuda, True: True, False: False}.get(cc.get("use_gpu", "auto"), has_cuda)
    print(f"COLMAP: {version_line}  (GPU features: {use_gpu})")

    profile = a.profile or cc.get("profile", "default")
    prof = PROFILES.get(profile, {})
    applied: dict = {}
    print(f"Profile: {profile}")
    cam = man["camera"]
    params = ",".join(f"{v:.6f}" for v in cam["params"])
    timings = {}

    fe = ["--database_path", str(db), "--image_path", str(img_dir),
          "--ImageReader.single_camera", "1", "--ImageReader.camera_model", cfg["camera"]["model"],
          "--ImageReader.camera_params", params]
    g = pick(binary, "feature_extractor", "FeatureExtraction.use_gpu", "SiftExtraction.use_gpu")
    if g:
        fe += [f"--{g}", "1" if use_gpu else "0"]
    fe += profile_args(binary, "feature_extractor", prof.get("feature_extractor", {}), applied)
    timings["feature_extractor"] = run(binary, "feature_extractor", fe, logs, "1_features")

    feats = [int(x) for x in re.findall(r"Features:\s+(\d+)", (logs / "colmap_1_features.log").read_text())]
    if feats:
        print(f"  SIFT features per image: median {int(np.median(feats))}, min {min(feats)}")
    mcmd = "exhaustive_matcher" if cc.get("matcher", "exhaustive") == "exhaustive" else "sequential_matcher"
    mm = ["--database_path", str(db)]
    g = pick(binary, mcmd, "FeatureMatching.use_gpu", "SiftMatching.use_gpu")
    if g:
        mm += [f"--{g}", "1" if use_gpu else "0"]
    mm += profile_args(binary, mcmd, prof.get("matcher", {}), applied)
    timings[mcmd] = run(binary, mcmd, mm, logs, "2_matching")

    mp = ["--database_path", str(db), "--image_path", str(img_dir), "--output_path", str(work / "sparse")]
    if not cfg["camera"].get("refine_intrinsics", False):
        for opt in ("Mapper.ba_refine_focal_length", "Mapper.ba_refine_principal_point", "Mapper.ba_refine_extra_params"):
            if pick(binary, "mapper", opt):
                mp += [f"--{opt}", "0"]
    mp += profile_args(binary, "mapper", prof.get("mapper", {}), applied)
    timings["mapper"] = run(binary, "mapper", mp, logs, "3_mapper")

    models = sorted((d for d in (work / "sparse").iterdir() if d.is_dir()), key=lambda d: d.name)
    if not models:
        raise PipelineError("COLMAP produced no model. Check logs/colmap_3_mapper.log, image overlap, blur and texture.")
    best, best_n, all_models = None, -1, {}
    for d in models:
        tmp = work / "sparse_txt_all" / d.name
        tmp.mkdir(parents=True, exist_ok=True)
        run(binary, "model_converter", ["--input_path", str(d), "--output_path", str(tmp), "--output_type", "TXT"], logs, f"4_convert_{d.name}")
        s = model_stats(tmp)
        all_models[d.name] = s["registered_images"]
        if s["registered_images"] > best_n:
            best, best_n = d, s["registered_images"]
    shutil.copytree(work / "sparse_txt_all" / best.name, work / "sparse_txt", dirs_exist_ok=True)
    run(binary, "model_analyzer", ["--path", str(best)], logs, "5_analyzer")
    stats = model_stats(work / "sparse_txt")
    total = len(man["images"])
    print(f"Selected model {best.name}: {stats['registered_images']}/{total} images registered, "
          f"{stats['points3d']} points, mean reprojection error {stats['mean_reprojection_error_px']:.3f} px, "
          f"median track length {stats['median_track_length']}")
    if len(models) > 1:
        print(f"  [WARN] {len(models)} models (images per model {all_models}); using the largest")

    dense = {"attempted": False}
    want_dense = cc.get("dense", "auto")
    if not a.sparse_only and (want_dense is True or (want_dense == "auto" and has_cuda)):
        dense["attempted"] = True
        dd = work / "dense"
        try:
            und = ["--image_path", str(img_dir), "--input_path", str(best), "--output_path", str(dd), "--output_type", "COLMAP"]
            if pick(binary, "image_undistorter", "max_image_size"):
                und += ["--max_image_size", str(int(cc.get("max_image_size", 640)))]
            timings["image_undistorter"] = run(binary, "image_undistorter", und, logs, "6_undistort")
            timings["patch_match_stereo"] = run(binary, "patch_match_stereo", [
                "--workspace_path", str(dd), "--workspace_format", "COLMAP",
                "--PatchMatchStereo.geom_consistency", "true"], logs, "7_patchmatch")
            timings["stereo_fusion"] = run(binary, "stereo_fusion", [
                "--workspace_path", str(dd), "--workspace_format", "COLMAP", "--input_type", "geometric",
                "--output_path", str(dd / "fused.ply")], logs, "8_fusion")
            (work / "dense_txt").mkdir(exist_ok=True)
            run(binary, "model_converter", ["--input_path", str(dd / "sparse"), "--output_path", str(work / "dense_txt"),
                                           "--output_type", "TXT"], logs, "9_convert_dense")
            from vrp.io import read_ply
            n_dense = len(read_ply(dd / "fused.ply")["x"])
            dense.update({"ok": True, "fused_points": n_dense})
            print(f"Dense: fused.ply with {n_dense} points")
        except PipelineError as e:
            dense.update({"ok": False, "error": str(e).splitlines()[0]})
            print(f"  [WARN] dense reconstruction failed; keeping the sparse model. {str(e).splitlines()[0]}")
    else:
        dense["reason"] = "sparse only requested" if a.sparse_only else ("COLMAP built without CUDA" if not has_cuda else "dense disabled in config")
        print(f"Dense skipped: {dense['reason']}")

    report = {"colmap": version_line, "cuda": has_cuda, "images_captured": total,
              "selected_model": best.name, "models": all_models, "sparse": {k: v for k, v in stats.items() if k != "registered_names"},
              "features_per_image": {"median": int(np.median(feats)) if feats else None, "min": min(feats) if feats else None},
              "unregistered": sorted(set(e["image"] for e in man["images"]) - set(stats["registered_names"])),
              "dense": dense, "timings_s": timings, "profile": profile, "profile_options": applied, "intrinsics_fixed": not cfg["camera"].get("refine_intrinsics", False)}
    write_json(logs / "gate2_reconstruction.json", report)
    print(f"Report: {logs / 'gate2_reconstruction.json'}")
    if stats["registered_images"] < 0.6 * total:
        print("  [WARN] fewer than 60% of images registered: inspect in `colmap gui` before continuing")
        if profile == "default":
            print("  Try: python3 scripts/run_colmap.py --config config.yaml --force --profile low_texture")
        return 3
    return 0


if __name__ == "__main__":
    main_guard(main)
