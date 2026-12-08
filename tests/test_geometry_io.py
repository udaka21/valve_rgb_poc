import numpy as np
import pytest

from vrp.config import PipelineError
from vrp.geometry import in_image, project, rotation_angle_deg, umeyama, umeyama_ransac
from vrp.io import (Camera, Image, Point3D, qvec_to_rotmat, read_colmap_array, read_model_text, read_ply,
                    rotmat_to_qvec, write_colmap_array, write_model_text, write_ply)


def random_rotation(rng):
    q = rng.normal(size=4)
    return qvec_to_rotmat(q / np.linalg.norm(q))


def test_quaternion_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        R = random_rotation(rng)
        assert np.allclose(qvec_to_rotmat(rotmat_to_qvec(R)), R, atol=1e-9)


def test_projection_matches_pinhole_formula():
    K = np.array([[600.0, 0, 320], [0, 610.0, 240], [0, 0, 1]])
    R, t = np.eye(3), np.array([0.0, 0, 1.0])
    X = np.array([[0.1, -0.05, 0.0], [0, 0, -2.0]])       # second point is behind the camera
    uv, z = project(X, R, t, K)
    assert np.allclose(uv[0], [320 + 600 * 0.1, 240 - 610 * 0.05])
    assert z[0] == pytest.approx(1.0) and z[1] < 0
    ok = in_image(uv, z, 640, 480)
    assert ok.tolist() == [True, False]


def test_camera_centre_convention():
    rng = np.random.default_rng(2)
    R, C = random_rotation(rng), rng.normal(size=3)
    im = Image(1, rotmat_to_qvec(R), -R @ C, 1, "a.png")
    assert np.allclose(im.center(), C)


def test_umeyama_recovers_similarity_with_outliers():
    rng = np.random.default_rng(3)
    src = rng.normal(size=(40, 3))
    s, R, t = 0.37, random_rotation(rng), np.array([0.2, -0.6, 0.4])
    dst = src @ (s * R).T + t + rng.normal(scale=1e-4, size=src.shape)
    dst[:5] += rng.normal(scale=0.2, size=(5, 3))        # 5 bad robot poses
    s2, R2, t2, inl = umeyama_ransac(src, dst, threshold=0.005)
    assert s2 == pytest.approx(s, rel=1e-3)
    assert rotation_angle_deg(R, R2) < 0.05
    assert not inl[:5].any() and inl[5:].all()


def test_umeyama_rejects_degenerate():
    with pytest.raises(PipelineError):
        umeyama(np.zeros((5, 3)), np.ones((5, 3)))


def test_ply_roundtrip(tmp_path):
    X = np.random.default_rng(4).normal(size=(50, 3)).astype(np.float32)
    rgb = np.random.default_rng(5).integers(0, 255, size=(50, 3)).astype(np.uint8)
    lab = np.arange(50) % 3 - 1
    write_ply(tmp_path / "a.ply", X, rgb, {"label": lab, "agreement": np.linspace(0, 1, 50)})
    v = read_ply(tmp_path / "a.ply")
    assert np.allclose(np.stack([v["x"], v["y"], v["z"]], 1), X)
    assert (v["red"] == rgb[:, 0]).all() and (v["label"] == lab).all()


def test_ascii_ply(tmp_path):
    (tmp_path / "b.ply").write_text("ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\n"
                                    "property float z\nend_header\n1 2 3\n4 5 6\n")
    v = read_ply(tmp_path / "b.ply")
    assert v["z"].tolist() == [3, 6]


def test_colmap_text_roundtrip(tmp_path):
    cams = {1: Camera(1, "PINHOLE", 640, 480, np.array([600, 601, 320, 240.0]))}
    im = Image(3, rotmat_to_qvec(np.eye(3)), np.array([0.1, 0.2, 0.3]), 1, "000003.png",
               np.array([[10.5, 20.25], [30.0, 40.0]]), np.array([7, -1]))
    imgs = {3: im, 4: Image(4, np.array([1, 0, 0, 0.0]), np.zeros(3), 1, "000004.png")}   # no 2D points
    pts = {7: Point3D(7, np.array([1.0, 2, 3]), np.array([10, 20, 30]), 0.5, np.array([3]), np.array([0]))}
    write_model_text(tmp_path, cams, imgs, pts)
    c2, i2, p2 = read_model_text(tmp_path)
    assert set(i2) == {3, 4} and i2[3].name == "000003.png" and len(i2[4].xys) == 0
    assert np.allclose(i2[3].xys, im.xys) and i2[3].point3d_ids.tolist() == [7, -1]
    assert p2[7].image_ids.tolist() == [3] and np.allclose(c2[1].K()[0, 0], 600)


def test_colmap_array_roundtrip(tmp_path):
    d = np.random.default_rng(6).random((7, 5)).astype(np.float32)
    write_colmap_array(tmp_path / "x.bin", d)
    assert np.allclose(read_colmap_array(tmp_path / "x.bin"), d)


def test_unsupported_camera_model_fails_clearly():
    with pytest.raises(PipelineError, match="not supported"):
        Camera(1, "OPENCV", 640, 480, np.zeros(8)).K()
