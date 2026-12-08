"""Multi-view fusion of 2D part labels (0 background, 1 body, 2 handle) onto 3D points.

Only visible, in-image observations vote. An image without a mask casts no votes (it is not
treated as background). A point gets the winning label only if it has at least `min_views`
votes and the winner holds at least `min_agreement` of the vote weight; otherwise UNKNOWN (-1).
Agreement measures multi-view consistency, not accuracy.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import PipelineError
from .geometry import in_image, project

N_LABELS = 3
UNKNOWN = -1


@dataclass
class FusionParams:
    min_views: int = 3
    min_agreement: float = 0.70
    use_probabilities: bool = True
    zbuffer_cell_px: int = 3
    depth_tol_rel: float = 0.01
    depth_tol_abs: float = 0.0     # in model units


class MaskStore:
    """Loads label masks (and optional probabilities) by image name, with size checks."""

    def __init__(self, mask_dir: Path, prob_dir: Path | None = None):
        self.mask_dir = Path(mask_dir)
        self.prob_dir = Path(prob_dir) if prob_dir else None
        if not self.mask_dir.is_dir():
            raise PipelineError(f"Mask folder not found: {self.mask_dir}")

    def get(self, image_name: str, width: int, height: int):
        stem = Path(image_name).stem
        p = self.mask_dir / f"{stem}.png"
        if not p.is_file():
            return None, None
        m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if m is None or m.ndim != 2:
            raise PipelineError(f"Mask is not a single-channel image: {p}")
        if m.shape != (height, width):
            raise PipelineError(f"Mask {p.name} is {m.shape[1]}x{m.shape[0]} but camera is "
                                f"{width}x{height}; masks must be on the projection image grid")
        if m.max() >= N_LABELS:
            raise PipelineError(f"Mask {p.name} has label {m.max()}; expected 0, 1, 2")
        prob = None
        if self.prob_dir is not None:
            q = self.prob_dir / f"{stem}.npz"
            if q.is_file():
                z = np.load(q)
                prob = np.stack([z["body"], z["handle"]], -1).astype(np.float32)
                if prob.shape[:2] != (height, width):
                    raise PipelineError(f"Probability map {q.name} does not match the camera size")
        return m, prob


def observation_weight(labels: np.ndarray, prob: np.ndarray | None, rows, cols) -> np.ndarray:
    """Weight of each observed label: its probability if available, else 1."""
    if prob is None:
        return np.ones(len(labels), np.float32)
    pb = prob[rows, cols, 0]
    ph = prob[rows, cols, 1]
    w = np.where(labels == 1, pb, np.where(labels == 2, ph, 1.0 - np.maximum(pb, ph)))
    return np.clip(w, 1e-3, 1.0).astype(np.float32)


def zbuffer_visible(uv: np.ndarray, z: np.ndarray, width: int, height: int, cell: int,
                    tol_rel: float, tol_abs: float) -> np.ndarray:
    """Point-splat z-buffer on a grid of `cell`-pixel cells. Inputs are the in-image points only."""
    cw, ch = (width + cell - 1) // cell, (height + cell - 1) // cell
    ci = np.clip((uv[:, 0] + 0.5).astype(int) // cell, 0, cw - 1)
    cj = np.clip((uv[:, 1] + 0.5).astype(int) // cell, 0, ch - 1)
    flat = cj * cw + ci
    zmin = np.full(cw * ch, np.inf)
    np.minimum.at(zmin, flat, z)
    return z <= zmin[flat] * (1 + tol_rel) + tol_abs


def depthmap_visible(uv: np.ndarray, z: np.ndarray, depth: np.ndarray,
                     tol_rel: float, tol_abs: float) -> np.ndarray:
    """Visible if the MVS depth at the pixel exists and the point is not behind it."""
    cols = np.clip(np.round(uv[:, 0]).astype(int), 0, depth.shape[1] - 1)
    rows = np.clip(np.round(uv[:, 1]).astype(int), 0, depth.shape[0] - 1)
    d = depth[rows, cols]
    return (d > 0) & (z <= d * (1 + tol_rel) + tol_abs)


def fuse_dense(X: np.ndarray, cameras: dict, images: dict, masks: MaskStore, params: FusionParams,
               depth_maps: dict | None = None):
    """X: (N,3) points in the COLMAP model frame. depth_maps: image name -> HxW array (optional)."""
    n = len(X)
    votes = np.zeros((n, N_LABELS), np.float32)
    counts = np.zeros(n, np.int32)
    used_images = 0
    for im in images.values():
        cam = cameras[im.camera_id]
        m, prob = masks.get(im.name, cam.width, cam.height)
        if m is None:
            continue
        used_images += 1
        uv, z = project(X, im.R(), im.tvec, cam.K())
        ok = in_image(uv, z, cam.width, cam.height)
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            continue
        if depth_maps is not None and im.name in depth_maps:
            vis = depthmap_visible(uv[idx], z[idx], depth_maps[im.name], params.depth_tol_rel, params.depth_tol_abs)
        else:
            vis = zbuffer_visible(uv[idx], z[idx], cam.width, cam.height, params.zbuffer_cell_px,
                                  params.depth_tol_rel, params.depth_tol_abs)
        idx = idx[vis]
        cols = np.clip(np.round(uv[idx, 0]).astype(int), 0, cam.width - 1)
        rows = np.clip(np.round(uv[idx, 1]).astype(int), 0, cam.height - 1)
        lab = m[rows, cols].astype(np.int64)
        w = observation_weight(lab, prob if params.use_probabilities else None, rows, cols)
        np.add.at(votes, (idx, lab), w)
        counts[idx] += 1
    if used_images == 0:
        raise PipelineError("No registered image has a mask; check the mask folder and file names")
    labels, agreement = decide(votes, counts, params)
    return labels, agreement, votes, counts, used_images


def fuse_sparse(points3d: dict, cameras: dict, images: dict, masks: MaskStore, params: FusionParams):
    """Vote with each sparse point's own COLMAP track (its actual 2D observations)."""
    cache = {}
    ids = np.array(sorted(points3d), dtype=np.int64)
    X = np.array([points3d[i].xyz for i in ids]) if len(ids) else np.zeros((0, 3))
    votes = np.zeros((len(ids), N_LABELS), np.float32)
    counts = np.zeros(len(ids), np.int32)
    used = set()
    for k, pid in enumerate(ids):
        p = points3d[pid]
        for img_id, p2d in zip(p.image_ids, p.point2d_idxs):
            im = images.get(int(img_id))
            if im is None:
                continue
            if im.id not in cache:
                cam = cameras[im.camera_id]
                cache[im.id] = masks.get(im.name, cam.width, cam.height)
            m, prob = cache[im.id]
            if m is None:
                continue
            if p2d >= len(im.xys):
                continue                        # track entry without a 2D observation: no vote
            used.add(im.id)
            x, y = im.xys[p2d]
            c = int(np.clip(round(x), 0, m.shape[1] - 1))
            r = int(np.clip(round(y), 0, m.shape[0] - 1))
            lab = int(m[r, c])
            w = observation_weight(np.array([lab]), prob if params.use_probabilities else None, r, c)[0]
            votes[k, lab] += w
            counts[k] += 1
    if not used:
        raise PipelineError("No registered image has a mask; check the mask folder and file names")
    labels, agreement = decide(votes, counts, params)
    return ids, X, labels, agreement, votes, counts, len(used)


def decide(votes: np.ndarray, counts: np.ndarray, params: FusionParams):
    total = votes.sum(1)
    best = votes.argmax(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        agreement = np.where(total > 0, votes.max(1) / total, 0.0)
    ok = (counts >= params.min_views) & (agreement >= params.min_agreement)
    labels = np.where(ok, best, UNKNOWN).astype(np.int32)
    return labels, agreement.astype(np.float32)
