"""Synthetic scenes with known geometry for tests (never mixed with experimental results)."""
import numpy as np

from vrp.io import Camera, Image, rotmat_to_qvec

W, H = 160, 120
K = np.array([[150.0, 0, 79.5], [0, 150.0, 59.5], [0, 0, 1]])


def look_at(centre, target=np.zeros(3), up=np.array([0, 0, 1.0])):
    """World -> camera (R, t) for an OpenCV camera at `centre` looking at `target`."""
    z = target - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [0, 1.0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])  # rows: camera x (right), y (down), z (forward) in world
    return R, -R @ centre


def ring_cameras(n=12, radius=0.6, height=0.15):
    cams = {1: Camera(1, "PINHOLE", W, H, np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]]))}
    imgs = {}
    for i in range(n):
        a = 2 * np.pi * i / n
        c = np.array([radius * np.cos(a), radius * np.sin(a), height])
        R, t = look_at(c)
        imgs[i + 1] = Image(i + 1, rotmat_to_qvec(R), t, 1, f"{i + 1:06d}.png")
    return cams, imgs


def valve_like_points(rng, n_body=3000, n_handle=1500):
    """Body: cylinder along x (r=0.03, length 0.12). Handle: flat plate above it (z=0.06)."""
    a = rng.uniform(0, 2 * np.pi, n_body)
    xb = np.stack([rng.uniform(-0.06, 0.06, n_body), 0.03 * np.cos(a), 0.03 * np.sin(a)], 1)
    xh = np.stack([rng.uniform(-0.01, 0.09, n_handle), rng.uniform(-0.012, 0.012, n_handle),
                   np.full(n_handle, 0.06) + rng.uniform(-0.002, 0.002, n_handle)], 1)
    X = np.vstack([xb, xh])
    lab = np.r_[np.ones(n_body, int), np.full(n_handle, 2)]
    return X, lab


def render_masks(X, lab, cams, imgs, splat=2):
    """Label image per camera: nearest surface sample wins (z-buffer), background 0."""
    from vrp.geometry import in_image, project
    out = {}
    for im in imgs.values():
        cam = cams[im.camera_id]
        uv, z = project(X, im.R(), im.tvec, cam.K())
        ok = in_image(uv, z, W, H)
        zbuf = np.full((H, W), np.inf)
        m = np.zeros((H, W), np.uint8)
        order = np.argsort(-z[ok])  # far to near, near overwrites
        for (u, v), zz, l in zip(uv[ok][order], z[ok][order], lab[ok][order]):
            c, r = int(round(u)), int(round(v))
            r0, r1, c0, c1 = max(r - splat, 0), min(r + splat + 1, H), max(c - splat, 0), min(c + splat + 1, W)
            sl = zbuf[r0:r1, c0:c1] > zz
            zbuf[r0:r1, c0:c1][sl] = zz
            m[r0:r1, c0:c1][sl] = l
        out[im.name] = m
    return out


def ball_valve_points(rng, phi_deg=90.0, noise=0.0005, body_arc_deg=240.0, n_body=4000, n_lever=2500):
    """TK-25A-like valve in its own frame (x flow, z stem): body cylinder r=22 mm, L=71 mm, seen over
    `body_arc_deg` of its circumference; lever plate at z=47 mm from 15 mm behind the stem to 100 mm."""
    a = np.radians(rng.uniform(-body_arc_deg / 2, body_arc_deg / 2, n_body)) + np.pi / 2
    body = np.stack([rng.uniform(-0.0355, 0.0355, n_body), 0.022 * np.cos(a), 0.022 * np.sin(a)], 1)
    s = rng.uniform(-0.015, 0.100, n_lever)
    w = rng.uniform(-0.011, 0.011, n_lever) * (1 - 0.15 * (s + 0.015) / 0.115)
    lever = np.stack([s, w, np.full(n_lever, 0.047)], 1)
    c, sn = np.cos(np.radians(phi_deg)), np.sin(np.radians(phi_deg))
    lever = lever @ np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]]).T
    body += rng.normal(scale=noise, size=body.shape)
    lever += rng.normal(scale=noise, size=lever.shape)
    return body, lever


def random_pose(rng):
    import cv2
    R = cv2.Rodrigues(rng.normal(size=3))[0]
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = rng.uniform(-0.5, 0.5, 3)
    return T
