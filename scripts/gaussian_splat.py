#!/usr/bin/env python3
"""Optional branch: 3D Gaussian splatting of the valve, for RENDERING ONLY (not used for measurement).

Trains Gaussians (gsplat) on the posed RGB images of the current session, initialised from the dense
MVS cloud, holds out every 8th image to measure render quality (PSNR), and renders an orbit video
and stills with the estimated stem axis and the ranked contact candidates drawn on top.
Runs in its own environment (.venv-splat: CUDA PyTorch + gsplat); see README_SPLAT.md.

Inputs : config paths (images, work/sparse_txt or work/dense_txt, work/dense/fused.ply,
         work/alignment.json, results/axis.json, results/candidates.json)
Outputs: results/splat/  test_*.png (render | photo), orbit.mp4, still_axis.png, still_plain.png,
         gaussians.ply (standard 3DGS layout, COLMAP model frame), logs/gate_splat.json
Usage  : python scripts/gaussian_splat.py --config config.yaml [--steps 15000] [--max-init 150000]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vrp.config import PipelineError, load_config, main_guard, path, read_json, write_json  # noqa: E402
from vrp.io import ply_rgb, ply_xyz, read_model_text, read_ply  # noqa: E402

SH_C0 = 0.28209479177387814


# ---------------------------------------------------------------------------
# Geometry helpers (numpy only: testable without a GPU)
# ---------------------------------------------------------------------------

def base_to_model(T_frame_colmap: np.ndarray):
    """Inverse of X_base = s R X_model + t  ->  function base->model, and s, R."""
    A = np.asarray(T_frame_colmap, float)
    sR, t = A[:3, :3], A[:3, 3]
    s = float(np.cbrt(np.linalg.det(sR)))
    R = sR / s
    return (lambda X: (np.atleast_2d(X) - t) @ R / s), s, R, t


def look_at_viewmat(C, target, up):
    """World-to-camera 4x4 (OpenCV: x right, y down, z forward) for a camera at C looking at target."""
    z = target - C
    z = z / np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-8:
        x = np.cross(z, [1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    V = np.eye(4)
    V[:3, :3] = R
    V[:3, 3] = -R @ C
    return V


def orbit_viewmats(cam_centres, cam_ups, target, n_frames):
    """Cameras on an arc around `target`, spanning the azimuth range the real cameras covered."""
    up = np.mean(cam_ups, axis=0)
    up /= np.linalg.norm(up)
    rel = cam_centres - target
    radius = float(np.median(np.linalg.norm(rel, axis=1)))
    h = rel @ up
    flat = rel - np.outer(h, up)
    e1 = flat.mean(0) / np.linalg.norm(flat.mean(0))      # mean viewing side: azimuths stay inside (-pi, pi)
    e2 = np.cross(up, e1)
    az = np.arctan2(flat @ e2, flat @ e1)
    a0, a1 = np.percentile(az, 5), np.percentile(az, 95)
    elev = float(np.median(np.arcsin(np.clip(h / np.linalg.norm(rel, axis=1), -1, 1))))
    out = []
    for a in np.concatenate([np.linspace(a0, a1, n_frames // 2), np.linspace(a1, a0, n_frames - n_frames // 2)]):
        d = math.cos(elev) * (math.cos(a) * e1 + math.sin(a) * e2) + math.sin(elev) * up
        out.append(look_at_viewmat(target + radius * d, target, up))
    return out, {"radius": radius, "azimuth_deg": [math.degrees(a0), math.degrees(a1)], "elevation_deg": math.degrees(elev)}


def project(V, K, X):
    Xc = np.atleast_2d(X) @ V[:3, :3].T + V[:3, 3]
    z = Xc[:, 2]
    uv = (Xc[:, :2] / z[:, None]) @ K[:2, :2].T + K[:2, 2]
    return uv, z


def draw_overlay(img, V, K, axis_pts_model, contacts_model, ranks):
    out = img.copy()
    uv, z = project(V, K, axis_pts_model)
    if (z > 0).all():
        p0, p1 = tuple(int(v) for v in uv[0]), tuple(int(v) for v in uv[1])
        cv2.line(out, p0, p1, (40, 40, 230), 3, cv2.LINE_AA)
        cv2.putText(out, "stem axis", (p1[0] + 6, p1[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 230), 1, cv2.LINE_AA)
    if len(contacts_model):
        uv, z = project(V, K, contacts_model)
        for (u, v), zz, r in zip(uv, z, ranks):
            if zz <= 0:
                continue
            c = (255, 160, 0) if r == 1 else (230, 200, 60)
            cv2.circle(out, (int(u), int(v)), 6 if r == 1 else 4, c, -1, cv2.LINE_AA)
            cv2.putText(out, f"#{r}", (int(u) + 6, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1, cv2.LINE_AA)
    return out


def write_gaussian_ply(p: Path, means, scales_log, quats, opac_logit, sh0, shN):
    """Standard 3DGS PLY (x y z nx ny nz f_dc_* f_rest_* opacity scale_* rot_*), viewable in common splat viewers."""
    n = len(means)
    rest = shN.transpose(0, 2, 1).reshape(n, -1)            # [N, 3*K] channel-major, as in the reference code
    cols = [means, np.zeros_like(means), sh0.reshape(n, 3), rest, opac_logit.reshape(n, 1), scales_log, quats]
    data = np.concatenate(cols, axis=1).astype(np.float32)
    names = (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in range(rest.shape[1])]
             + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {n}\n".encode())
        for nm in names:
            f.write(f"property float {nm}\n".encode())
        f.write(b"end_header\n")
        data.tofile(f)


# ---------------------------------------------------------------------------
# Training (needs CUDA PyTorch + gsplat)
# ---------------------------------------------------------------------------

def ssim(img1, img2):
    import torch
    import torch.nn.functional as F
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    g = torch.exp(-((torch.arange(11, device=img1.device) - 5.0) ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum())
    w = (g[:, None] @ g[None, :]).expand(3, 1, 11, 11).contiguous()
    a, b = img1.permute(0, 3, 1, 2), img2.permute(0, 3, 1, 2)
    mu1, mu2 = F.conv2d(a, w, padding=5, groups=3), F.conv2d(b, w, padding=5, groups=3)
    s11 = F.conv2d(a * a, w, padding=5, groups=3) - mu1 ** 2
    s22 = F.conv2d(b * b, w, padding=5, groups=3) - mu2 ** 2
    s12 = F.conv2d(a * b, w, padding=5, groups=3) - mu1 * mu2
    m = ((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s11 + s22 + C2))
    return m.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--max-init", type=int, default=150000, help="max dense points used to initialise Gaussians")
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--test-every", type=int, default=8)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    try:
        import torch
        from gsplat import rasterization
        from gsplat.strategy import DefaultStrategy
    except ImportError as e:
        raise PipelineError(f"{e}. Run this in .venv-splat (CUDA PyTorch + gsplat): see README_SPLAT.md")
    if not torch.cuda.is_available():
        raise PipelineError("PyTorch sees no CUDA GPU: install the CUDA 12.8 build of PyTorch (README_SPLAT.md)")
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    cfg = load_config(a.config)
    work, res, logs = path(cfg, "work"), path(cfg, "results"), path(cfg, "logs")
    out = res / "splat"
    out.mkdir(parents=True, exist_ok=True)
    model_dir = work / "dense_txt" if (work / "dense_txt" / "images.txt").is_file() else work / "sparse_txt"
    cams, imgs, pts = read_model_text(model_dir)
    img_dir = path(cfg, "images")
    names = sorted(im.name for im in imgs.values())
    by_name = {im.name: im for im in imgs.values()}
    test = set(names[::a.test_every])
    train = [n for n in names if n not in test]
    if len(train) < 5:
        raise PipelineError(f"Only {len(train)} training images")

    def load(n):
        im = cv2.imread(str(img_dir / n))
        if im is None:
            raise PipelineError(f"Cannot read {img_dir / n}")
        return torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).float().div(255).to(dev)

    def cam_tensors(n):
        im = by_name[n]
        V = np.eye(4)
        V[:3, :3] = im.R()
        V[:3, 3] = im.tvec
        c = cams[im.camera_id]
        return torch.tensor(V, dtype=torch.float32, device=dev), torch.tensor(c.K(), dtype=torch.float32, device=dev), c.width, c.height

    gt = {n: load(n) for n in names}
    camt = {n: cam_tensors(n) for n in names}

    # Initialisation: dense MVS points (preferred) or sparse points, in the COLMAP model frame.
    fused = work / "dense" / "fused.ply"
    if fused.is_file():
        v = read_ply(fused)
        X, rgb = ply_xyz(v), ply_rgb(v)
        init_src = "dense MVS"
    else:
        X = np.array([p.xyz for p in pts.values()])
        rgb = np.array([p.rgb for p in pts.values()]).astype(np.uint8)
        init_src = "sparse SfM"
    if len(X) > a.max_init:
        keep = rng.choice(len(X), a.max_init, replace=False)
        X, rgb = X[keep], (rgb[keep] if rgb is not None else None)
    if rgb is None:
        rgb = np.full((len(X), 3), 128, np.uint8)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(X).query(X, k=4)
    nn = np.clip(d[:, 1:].mean(1), 1e-7, None)
    centres = np.array([by_name[n].center() for n in names])
    scene_scale = float(np.linalg.norm(centres - centres.mean(0), axis=1).max()) * 1.1

    N = len(X)
    K_sh = (a.sh_degree + 1) ** 2
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(X, dtype=torch.float32, device=dev)),
        "scales": torch.nn.Parameter(torch.log(torch.tensor(nn, dtype=torch.float32, device=dev))[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.nn.functional.normalize(torch.randn(N, 4, device=dev), dim=-1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((N,), 0.1, device=dev))),
        "sh0": torch.nn.Parameter(((torch.tensor(rgb, dtype=torch.float32, device=dev) / 255 - 0.5) / SH_C0)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(N, K_sh - 1, 3, device=dev)),
    })
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in params}
    sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / a.steps))
    strategy = DefaultStrategy(refine_stop_iter=int(0.6 * a.steps), reset_every=3000, verbose=False)
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state(scene_scale=scene_scale)

    def render(V, K, w, h, sh_deg):
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        img, alpha, info = rasterization(
            means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]), colors=colors, viewmats=V[None], Ks=K[None],
            width=w, height=h, sh_degree=sh_deg, packed=False)
        return img[0].clamp(0, 1), info

    print(f"Gaussian splatting: {len(train)} train / {len(test)} test images, {N} initial Gaussians from {init_src}, "
          f"{a.steps} steps")
    t0 = time.time()
    for step in range(a.steps):
        n = train[rng.integers(len(train))]
        V, K, w, h = camt[n]
        img, info = render(V, K, w, h, min(step // 1000, a.sh_degree))
        strategy.step_pre_backward(params, opts, state, step, info)
        l1 = (img - gt[n]).abs().mean()
        loss = 0.8 * l1 + 0.2 * (1 - ssim(img[None], gt[n][None]))
        loss.backward()
        strategy.step_post_backward(params, opts, state, step, info, packed=False)
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()
        if step % 1000 == 0 or step == a.steps - 1:
            print(f"  step {step:6d}  loss {loss.item():.4f}  gaussians {len(params['means'])}  {time.time() - t0:.0f}s")
    train_s = time.time() - t0

    # Held-out views: PSNR (render vs photo), side-by-side images.
    psnrs = []
    with torch.no_grad():
        for n in sorted(test):
            V, K, w, h = camt[n]
            img, _ = render(V, K, w, h, a.sh_degree)
            mse = ((img - gt[n]) ** 2).mean().item()
            psnrs.append(10 * math.log10(1.0 / max(mse, 1e-12)))
            pair = np.hstack([(img.cpu().numpy() * 255).astype(np.uint8), (gt[n].cpu().numpy() * 255).astype(np.uint8)])
            cv2.imwrite(str(out / f"test_{Path(n).stem}.png"), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))

    # Overlay geometry from the measurement path (robot base frame -> COLMAP model frame).
    al = read_json(work / "alignment.json")
    to_model, s, R, t = base_to_model(al["T_frame_colmap"])
    axis_pts, contacts, ranks = None, np.zeros((0, 3)), []
    if (res / "axis.json").is_file():
        ax = read_json(res / "axis.json")
        o, nvec = np.array(ax["stem_axis"]["point"]), np.array(ax["stem_axis"]["direction"])
        axis_pts = to_model(np.stack([o - 0.04 * nvec, o + 0.09 * nvec]))
        target = to_model(o)[0]
    else:
        target = np.median(X, axis=0)
    if (res / "candidates.json").is_file():
        cj = read_json(res / "candidates.json")
        kept = sorted([c for c in cj["candidates"] if c.get("rank")], key=lambda c: c["rank"])
        if kept:
            contacts = to_model(np.array([c["position"] for c in kept]))
            ranks = [c["rank"] for c in kept]

    ups = np.array([-by_name[n].R()[1] for n in names])      # camera "up" (= -y axis) in the model frame
    views, orbit = orbit_viewmats(centres, ups, target, a.frames)
    c0 = cams[by_name[names[0]].camera_id]
    Kn, W, H = c0.K(), c0.width, c0.height
    vw = cv2.VideoWriter(str(out / "orbit.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    with torch.no_grad():
        for i, Vn in enumerate(views):
            Vt = torch.tensor(Vn, dtype=torch.float32, device=dev)
            Kt = torch.tensor(Kn, dtype=torch.float32, device=dev)
            img, _ = render(Vt, Kt, W, H, a.sh_degree)
            frame = cv2.cvtColor((img.cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            over = draw_overlay(frame, Vn, Kn, axis_pts, contacts, ranks) if axis_pts is not None else frame
            vw.write(over)
            if i == len(views) // 4:
                cv2.imwrite(str(out / "still_plain.png"), frame)
                cv2.imwrite(str(out / "still_axis.png"), over)
    vw.release()

    g = {k: params[k].detach().cpu().numpy() for k in params}
    write_gaussian_ply(out / "gaussians.ply", g["means"], g["scales"], g["quats"], g["opacities"], g["sh0"], g["shN"])
    report = {"purpose": "rendering only; not used for any measurement", "init": init_src, "initial_gaussians": N,
              "final_gaussians": int(len(g["means"])), "steps": a.steps, "train_images": len(train),
              "test_images": len(test), "test_psnr_db": {"mean": float(np.mean(psnrs)), "min": float(np.min(psnrs)),
                                                         "max": float(np.max(psnrs))},
              "train_time_s": train_s, "orbit": orbit, "frame": "COLMAP model frame (overlays mapped from robot base)",
              "gsplat_api": "rasterization + DefaultStrategy"}
    write_json(logs / "gate_splat.json", report)
    print(f"Test PSNR on {len(test)} held-out views: mean {np.mean(psnrs):.2f} dB (min {np.min(psnrs):.2f}, max {np.max(psnrs):.2f})")
    print(f"Outputs in {out}: orbit.mp4, still_axis.png, still_plain.png, test_*.png, gaussians.ply")
    return 0


if __name__ == "__main__":
    main_guard(main)
