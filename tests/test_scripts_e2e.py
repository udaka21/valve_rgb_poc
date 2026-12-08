"""Plumbing test: fake Valve_Pipeline session -> import -> check -> (synthetic COLMAP model) -> align -> fuse.

COLMAP itself is not run here; a synthetic model in a known similarity frame stands in for it.
"""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from synthetic import H, K, W, render_masks, ring_cameras, valve_like_points
from vrp.io import Image, Point3D, read_ply, rotmat_to_qvec, write_model_text, write_ply

REPO = Path(__file__).resolve().parents[1]


def run(args, cwd):
    r = subprocess.run([sys.executable] + args, cwd=cwd, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def make_session(root: Path, n=20):
    """Valve_Pipeline-style session of a synthetic valve, with poses in a 'base' frame."""
    rng = np.random.default_rng(0)
    X, lab = valve_like_points(rng)
    cams, imgs = ring_cameras(n=n, radius=0.5, height=0.3)
    masks = render_masks(X, lab, cams, imgs)
    # base frame = world shifted (valve at (0.15, -0.66, 0.35) in base)
    off = np.array([0.15, -0.66, 0.35])
    sess = root / "S99"
    sess.mkdir(parents=True)
    rows = []
    for k, im in enumerate(imgs.values()):
        d = sess / f"capture_{k + 1:03d}_20261206_1200{k:02d}"
        d.mkdir()
        tex = (rng.random((H // 4, W // 4, 3)) * 255).astype(np.uint8)
        cv2.imwrite(str(d / "color.png"), cv2.resize(tex, (W, H), interpolation=cv2.INTER_NEAREST))
        m = masks[im.name]
        cv2.imwrite(str(d / "mask_body.png"), (m == 1).astype(np.uint8) * 255)
        cv2.imwrite(str(d / "mask_handle.png"), (m == 2).astype(np.uint8) * 255)
        meta = {"camera": {"timestamp_ms": 1000.0 * k, "intrinsics": {"fx": K[0, 0], "fy": K[1, 1], "ppx": K[0, 2],
                                                                        "ppy": K[1, 2], "width": W, "height": H}},
                "enhancement": {"applied": False}, "detection": {"detected": True},
                "segmentation": {"body_px": int((m == 1).sum()), "handle_px": int((m == 2).sum())}}
        (d / "metadata.json").write_text(json.dumps(meta))
        Rcw = im.R().T
        C = im.center() + off
        q = rotmat_to_qvec(Rcw)
        rows.append({"capture_id": d.name, "robot_moving": "1" if k == 3 else "0", "robot_valid": "1",
                     "session_tag": "S99", **{f"cam_base_t{a}_m": C[i] for i, a in enumerate("xyz")},
                     **{f"cam_base_q{a}": q[i] for i, a in enumerate("wxyz")}})
    with open(sess / "pose_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return sess, X, lab, cams, imgs, off


def test_pipeline_plumbing(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(REPO / "scripts", repo / "scripts")
    sess, X, lab, cams, imgs, off = make_session(tmp_path)
    cfg = yaml.safe_load((REPO / "config.yaml").read_text())
    cfg["dataset"]["source_session"] = str(sess)
    cfg["reference"]["valve_gt"] = None
    (repo / "config.yaml").write_text(yaml.safe_dump(cfg))

    code, out = run(["scripts/import_captures.py", "--config", "config.yaml"], repo)
    assert code == 0, out
    assert "Imported 19 images" in out                      # capture 4 had robot_moving = 1
    man = json.loads((repo / "logs/manifest.json").read_text())
    assert man["camera"]["params"][0] == K[0, 0]

    code, out = run(["scripts/check_images.py", "--config", "config.yaml"], repo)
    assert code in (0, 3), out                               # 19 < 40 views gives a warning only
    assert (repo / "results/gate1_montage.jpg").is_file()

    # Synthetic "COLMAP" model: world frame scaled by 1/0.4 and rotated, registered images only.
    s_true = 0.4                                            # metres per COLMAP unit
    Rw = cv2.Rodrigues(np.array([0.3, -0.2, 0.5]))[0]
    imported = {e["capture_id"]: e["image"] for e in man["images"]}
    caps = sorted(d.name for d in sess.iterdir() if d.is_dir())
    cimgs = {}
    for k, im in enumerate(imgs.values()):
        name = imported.get(caps[k])
        if name is None:
            continue
        # X_colmap = Rw (X_world) / s  ->  camera: Xc = R X_world + t = R Rw^T s X_colmap + t
        Rn = im.R() @ Rw.T
        cimgs[k + 1] = Image(k + 1, rotmat_to_qvec(Rn), im.tvec / s_true, 1, name)
    model = repo / "work/sparse_txt"
    pts = {i + 1: Point3D(i + 1, Rw @ X[i] / s_true, np.array([200, 200, 200]), 0.5, np.array([]), np.array([]))
           for i in range(0, len(X), 10)}
    write_model_text(model, cams, cimgs, pts)
    write_model_text(repo / "work/dense_txt", cams, cimgs, {})
    Xd, _ = valve_like_points(np.random.default_rng(5), 1500, 800)
    write_ply(repo / "work/dense/fused.ply", Xd @ Rw.T / s_true)

    code, out = run(["scripts/align_to_robot.py", "--config", "config.yaml"], repo)
    assert code == 0, out
    al = json.loads((repo / "work/alignment.json").read_text())
    assert abs(al["scale_m_per_unit"] - s_true) < 1e-4
    assert al["position_residual_mm"]["max_inlier"] < 0.1 and al["orientation_residual_deg"]["median"] < 0.01
    sp = read_ply(repo / "results/sparse_base.ply")
    assert np.allclose(np.stack([sp["x"], sp["y"], sp["z"]], 1), X[::10] + off, atol=1e-4)

    code, out = run(["scripts/fuse_labels.py", "--config", "config.yaml"], repo)
    assert code == 0, out
    summ = json.loads((repo / "logs/gate3_fusion.json").read_text())
    assert summ["mode"] == "dense" and summ["visibility"] == "point_zbuffer"
    assert summ["counts"]["body"] > 500 and summ["counts"]["handle"] > 300
    assert len(list((repo / "results/gate3_overlays").glob("*.jpg"))) > 0

    code, out = run(["scripts/estimate_axis.py", "--config", "config.yaml"], repo)
    assert code in (0, 3), out
    ax = json.loads((repo / "results/axis.json").read_text())
    n = np.array(ax["stem_axis"]["direction"])
    assert abs(n @ [0, 0, 1]) > 0.99                         # synthetic handle plate is horizontal
    assert (repo / "results/gate4_axis.png").is_file()

    code, out = run(["scripts/grasp_candidates.py", "--config", "config.yaml"], repo)
    assert code == 0, out
    assert (repo / "results/candidates.csv").read_text().count("\n") > 3
    assert (repo / "results/gate5_candidates.png").is_file()

    code, out = run(["scripts/evaluate.py", "--config", "config.yaml"], repo)
    assert code == 0, out
    md = (repo / "results/metrics.md").read_text()
    assert "Axis" in md and "unchecked" in md and "N/A" in md


def test_import_refuses_to_overwrite(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(REPO / "scripts", repo / "scripts")
    sess, *_ = make_session(tmp_path, n=4)
    cfg = yaml.safe_load((REPO / "config.yaml").read_text())
    cfg["dataset"]["source_session"] = str(sess)
    (repo / "config.yaml").write_text(yaml.safe_dump(cfg))
    assert run(["scripts/import_captures.py", "--config", "config.yaml"], repo)[0] == 0
    code, out = run(["scripts/import_captures.py", "--config", "config.yaml"], repo)
    assert code == 2 and "--force" in out


def test_missing_session_fails_clearly(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(REPO / "scripts", repo / "scripts")
    cfg = yaml.safe_load((REPO / "config.yaml").read_text())
    cfg["dataset"]["source_session"] = str(tmp_path / "nope")
    (repo / "config.yaml").write_text(yaml.safe_dump(cfg))
    code, out = run(["scripts/import_captures.py", "--config", "config.yaml"], repo)
    assert code == 2 and "not found" in out


def test_capture_monitor_on_synthetic_session(tmp_path):
    sess, X, lab, cams, imgs, off = make_session(tmp_path, n=20)
    code, out = run([str(REPO / "scripts/capture_monitor.py"), "--session", str(sess)], tmp_path)
    assert code == 3, out                                    # 19 good views < 40: not ready yet
    assert "good views: 19" in out and "robot moving" in out
    assert "TO DO" in out and "more good views" in out
    # synthetic valve sits at `off` in the base frame: the camera-axes estimate must find it
    line = [l for l in out.splitlines() if "valve at" in l][0]
    est = np.array([float(v) for v in line.split("[")[1].split("]")[0].split(",")])
    assert np.linalg.norm(est - off) < 0.01


def test_import_rejects_webcam_captures(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(REPO / "scripts", repo / "scripts")
    sess, *_ = make_session(tmp_path, n=4)
    d = sorted(p for p in sess.iterdir() if p.is_dir())[1]
    meta = json.loads((d / "metadata.json").read_text())
    meta["camera"]["has_depth"] = False
    (d / "metadata.json").write_text(json.dumps(meta))
    cfg = yaml.safe_load((REPO / "config.yaml").read_text())
    cfg["dataset"]["source_session"] = str(sess)
    (repo / "config.yaml").write_text(yaml.safe_dump(cfg))
    code, out = run(["scripts/import_captures.py", "--config", "config.yaml"], repo)
    assert code == 2 and "webcam" in out
