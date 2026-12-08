"""Camera projection and similarity alignment."""
from __future__ import annotations

import numpy as np

from .config import PipelineError


def project(X: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray):
    """World points (N,3) -> pixels (N,2) and camera depth z (N,). COLMAP: Xc = R X + t."""
    Xc = X @ R.T + t
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * Xc[:, 0] / z + K[0, 2]
        v = K[1, 1] * Xc[:, 1] / z + K[1, 2]
    return np.stack([u, v], 1), z


def in_image(uv: np.ndarray, z: np.ndarray, width: int, height: int) -> np.ndarray:
    """Valid projections: in front of the camera and inside the image (pixel centres at integers)."""
    return (z > 0) & (uv[:, 0] >= -0.5) & (uv[:, 0] < width - 0.5) & (uv[:, 1] >= -0.5) & (uv[:, 1] < height - 0.5)


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Least-squares s, R, t with dst ≈ s R src + t (Umeyama 1991)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 3 or src.shape != dst.shape:
        raise PipelineError("Similarity alignment needs at least 3 point pairs of equal shape")
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    var_s = (xs ** 2).sum() / len(src)
    if var_s < 1e-18:
        raise PipelineError("Similarity alignment: source points are all at one place")
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = (D * np.diag(S)).sum() / var_s if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def umeyama_ransac(src, dst, threshold: float, iters: int = 2000, seed: int = 0):
    """Robust similarity: RANSAC on 3-point samples, then refit on inliers. threshold in dst units."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    n = len(src)
    if n < 3:
        raise PipelineError(f"Need at least 3 cameras with robot poses for alignment, got {n}")
    rng = np.random.default_rng(seed)
    best = np.zeros(n, bool)
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        try:
            s, R, t = umeyama(src[idx], dst[idx])
        except (PipelineError, np.linalg.LinAlgError):
            continue
        if not np.isfinite(s) or s <= 0:
            continue
        inl = np.linalg.norm(src @ (s * R).T + t - dst, axis=1) < threshold
        if inl.sum() > best.sum():
            best = inl
    if best.sum() < 3:
        raise PipelineError("Alignment RANSAC found fewer than 3 consistent cameras; "
                            "check the robot poses and the reconstruction")
    s, R, t = umeyama(src[best], dst[best])
    for _ in range(3):  # re-collect inliers with the refined model
        inl = np.linalg.norm(src @ (s * R).T + t - dst, axis=1) < threshold
        if inl.sum() < 3:
            break
        s, R, t = umeyama(src[inl], dst[inl])
        best = inl
    return s, R, t, best


def rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def quat_wxyz_to_rotmat(q) -> np.ndarray:
    from .io import qvec_to_rotmat
    return qvec_to_rotmat(q)


def voxel_downsample(X: np.ndarray, voxel: float):
    """Return indices of one representative point per voxel (the first one)."""
    if voxel <= 0:
        return np.arange(len(X))
    keys = np.floor(X / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return np.sort(idx)
