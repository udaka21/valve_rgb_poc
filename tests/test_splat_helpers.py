"""Numpy-only parts of the optional Gaussian-splatting branch (the GPU training is not run here)."""
import numpy as np

import gaussian_splat as gs
from synthetic import look_at as synth_look_at
from vrp.io import read_ply


def test_look_at_matches_opencv_convention():
    C, target, up = np.array([0.6, 0.1, 0.3]), np.zeros(3), np.array([0, 0, 1.0])
    V = gs.look_at_viewmat(C, target, up)
    R_ref, t_ref = synth_look_at(C, target, up)
    assert np.allclose(V[:3, :3], R_ref) and np.allclose(V[:3, 3], t_ref)
    K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    uv, z = gs.project(V, K, target)
    assert np.allclose(uv[0], [320, 240]) and z[0] > 0          # target at the image centre
    uv_up, _ = gs.project(V, K, target + [0, 0, 0.05])
    assert uv_up[0, 1] < 240                                       # world up appears higher in the image


def test_base_to_model_inverts_similarity():
    rng = np.random.default_rng(0)
    import cv2
    R = cv2.Rodrigues(rng.normal(size=3))[0]
    s, t = 0.09, np.array([0.1, -0.5, 0.3])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = s * R, t
    Xm = rng.normal(size=(10, 3))
    Xb = Xm @ (s * R).T + t
    to_model, s2, R2, t2 = gs.base_to_model(T)
    assert np.allclose(to_model(Xb), Xm) and abs(s2 - s) < 1e-12


def test_orbit_stays_in_observed_arc_and_looks_at_target():
    target, up = np.array([0.0, 0, 0]), np.array([0, 0, 1.0])
    az = np.radians(np.linspace(150, 250, 20))           # straddles +-180 deg: wrap-around case
    C = np.stack([0.5 * np.cos(az), 0.5 * np.sin(az), np.full(20, 0.1)], 1)
    ups = np.tile(up, (20, 1))
    views, info = gs.orbit_viewmats(C, ups, target, 40)
    assert len(views) == 40 and abs(info["radius"] - np.linalg.norm(C[0])) < 1e-9
    K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    for V in views:
        uv, z = gs.project(V, K, target)
        assert np.allclose(uv[0], [320, 240], atol=1e-6) and z[0] > 0
        Cv = -V[:3, :3].T @ V[:3, 3]
        a = np.degrees(np.arctan2(Cv[1], Cv[0])) % 360
        assert 150 - 1 <= a <= 250 + 1                     # never swings round to the unseen side


def test_gaussian_ply_layout(tmp_path):
    n, k = 5, 15
    rng = np.random.default_rng(1)
    gs.write_gaussian_ply(tmp_path / "g.ply", rng.normal(size=(n, 3)), rng.normal(size=(n, 3)), rng.normal(size=(n, 4)),
                          rng.normal(size=n), rng.normal(size=(n, 1, 3)), rng.normal(size=(n, k, 3)))
    v = read_ply(tmp_path / "g.ply")
    assert len(v["x"]) == n and "f_rest_44" in v and "rot_3" in v and "opacity" in v
