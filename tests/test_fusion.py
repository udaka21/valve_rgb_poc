import cv2
import numpy as np
import pytest

from synthetic import H, W, render_masks, ring_cameras, valve_like_points
from vrp.config import PipelineError
from vrp.fusion import UNKNOWN, FusionParams, MaskStore, fuse_dense, fuse_sparse, zbuffer_visible
from vrp.io import Camera, Image, Point3D, rotmat_to_qvec


def write_masks(d, masks):
    d.mkdir(parents=True, exist_ok=True)
    for name, m in masks.items():
        cv2.imwrite(str(d / name), m)


def test_zbuffer_rejects_point_behind_surface():
    uv = np.array([[50.0, 50.0], [50.2, 49.9], [80.0, 80.0]])
    z = np.array([1.0, 1.5, 2.0])           # point 2 is behind point 1 on (almost) the same pixel
    vis = zbuffer_visible(uv, z, 100, 100, cell=3, tol_rel=0.01, tol_abs=0.0)
    assert vis.tolist() == [True, False, True]


def test_dense_fusion_recovers_parts(tmp_path):
    rng = np.random.default_rng(0)
    X, lab = valve_like_points(rng)
    cams, imgs = ring_cameras(n=12)
    write_masks(tmp_path / "m", render_masks(X, lab, cams, imgs))
    # Fuse a fresh sample of the same surfaces (as a dense MVS cloud would be).
    Xq, labq = valve_like_points(np.random.default_rng(1), 1500, 800)
    labels, agreement, votes, counts, used = fuse_dense(
        Xq, cams, imgs, MaskStore(tmp_path / "m"), FusionParams(depth_tol_abs=0.004))
    assert used == 12
    known = labels != UNKNOWN
    # The cameras look down from one ring, so the underside and grazing parts are seen by too few
    # views: they must become UNKNOWN (never guessed), and everything labelled must be right.
    assert known.mean() > 0.7
    assert (counts[~known] < 3).all()
    acc = (labels[known] == labq[known]).mean()
    assert acc > 0.95, acc
    assert (labels[known & (labq == 2)] == 2).sum() > 300


def test_missing_masks_do_not_vote_as_background(tmp_path):
    rng = np.random.default_rng(0)
    X, lab = valve_like_points(rng, 500, 300)
    cams, imgs = ring_cameras(n=6)
    masks = render_masks(X, lab, cams, imgs)
    write_masks(tmp_path / "m", {k: v for k, v in list(masks.items())[:3]})   # half the masks missing
    labels, _, votes, counts, used = fuse_dense(X, cams, imgs, MaskStore(tmp_path / "m"), FusionParams(min_views=1))
    assert used == 3
    assert counts.max() <= 3


def test_min_views_and_agreement_give_unknown(tmp_path):
    cams = {1: Camera(1, "PINHOLE", W, H, np.array([150, 150, 79.5, 59.5]))}
    imgs = {i: Image(i, rotmat_to_qvec(np.eye(3)), np.array([0, 0, 1.0]), 1, f"{i:06d}.png") for i in range(1, 5)}
    X = np.zeros((1, 3))                     # projects to the principal point in every image
    d = tmp_path / "m"
    d.mkdir()
    for i, val in zip(range(1, 5), (1, 1, 2, 2)):   # 2 body vs 2 handle: agreement 0.5
        m = np.zeros((H, W), np.uint8)
        m[55:65, 75:85] = val
        cv2.imwrite(str(d / f"{i:06d}.png"), m)
    labels, agreement, *_ = fuse_dense(X, cams, imgs, MaskStore(d), FusionParams(min_views=3))
    assert labels[0] == UNKNOWN and agreement[0] == pytest.approx(0.5)
    labels, *_ = fuse_dense(X, cams, imgs, MaskStore(d), FusionParams(min_views=5, min_agreement=0.4))
    assert labels[0] == UNKNOWN              # only 4 views


def test_sparse_fusion_uses_tracks(tmp_path):
    cams = {1: Camera(1, "PINHOLE", W, H, np.array([150, 150, 79.5, 59.5]))}
    imgs, d = {}, tmp_path / "m"
    d.mkdir()
    for i in range(1, 4):
        im = Image(i, rotmat_to_qvec(np.eye(3)), np.zeros(3), 1, f"{i:06d}.png",
                   np.array([[10.0, 10.0], [100.0, 100.0]]), np.array([1, 2]))
        imgs[i] = im
        m = np.zeros((H, W), np.uint8)
        m[8:13, 8:13] = 2                    # handle under the first feature
        cv2.imwrite(str(d / im.name), m)
    pts = {1: Point3D(1, np.zeros(3), np.zeros(3, int), 0.3, np.array([1, 2, 3]), np.array([0, 0, 0])),
           2: Point3D(2, np.ones(3), np.zeros(3, int), 0.3, np.array([1, 2]), np.array([1, 1]))}
    ids, X, labels, agreement, votes, counts, used = fuse_sparse(pts, cams, imgs, MaskStore(d), FusionParams())
    assert labels.tolist() == [2, UNKNOWN]   # point 2 has only 2 observations
    assert counts.tolist() == [3, 2]


def test_mask_size_mismatch_is_an_error(tmp_path):
    cams, imgs = ring_cameras(n=2)
    d = tmp_path / "m"
    d.mkdir()
    for im in imgs.values():
        cv2.imwrite(str(d / im.name), np.zeros((10, 10), np.uint8))
    with pytest.raises(PipelineError, match="projection image grid"):
        fuse_dense(np.zeros((1, 3)), cams, imgs, MaskStore(d), FusionParams())


def test_probabilities_weight_votes(tmp_path):
    cams = {1: Camera(1, "PINHOLE", W, H, np.array([150, 150, 79.5, 59.5]))}
    imgs = {i: Image(i, rotmat_to_qvec(np.eye(3)), np.array([0, 0, 1.0]), 1, f"{i:06d}.png") for i in range(1, 4)}
    d, p = tmp_path / "m", tmp_path / "p"
    d.mkdir(), p.mkdir()
    for i, (val, pb, ph) in zip(range(1, 4), ((1, 0.95, 0.1), (1, 0.9, 0.2), (2, 0.4, 0.55))):
        m = np.zeros((H, W), np.uint8)
        m[55:65, 75:85] = val
        cv2.imwrite(str(d / f"{i:06d}.png"), m)
        np.savez(p / f"{i:06d}.npz", body=np.full((H, W), pb, np.float16), handle=np.full((H, W), ph, np.float16))
    labels, agreement, votes, *_ = fuse_dense(np.zeros((1, 3)), cams, imgs, MaskStore(d, p), FusionParams())
    assert labels[0] == 1
    assert votes[0, 1] == pytest.approx(1.85, abs=1e-2) and votes[0, 2] == pytest.approx(0.55, abs=1e-2)
