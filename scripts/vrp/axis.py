"""Ball-valve articulation hypothesis from labelled 3D points (metres).

Stem axis direction n = normal of the lever blade plane (RANSAC), oriented from body to lever.
Flow axis d = axis of the body cylinder, searched in the plane perpendicular to n (a ball valve's
stem is perpendicular to its flow axis). The stem line passes through the lever pivot; the ball
centre (origin) is the point of the flow axis closest to that line. Their closest distance is
reported as a consistency residual. This is a geometric hypothesis of where the lever turns,
not measured kinematics.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import PipelineError


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise PipelineError("zero-length direction")
    return v / n


def plane_basis(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = unit(np.cross(n, a))
    return e1, np.cross(n, e1)


def fit_plane_ransac(P, threshold, iters=1000, seed=0):
    """Returns (unit normal, point on plane, inlier mask, inlier RMS). Refit by PCA on inliers."""
    P = np.asarray(P, float)
    if len(P) < 10:
        raise PipelineError(f"Plane fit needs at least 10 points, got {len(P)}")
    rng = np.random.default_rng(seed)
    best = np.zeros(len(P), bool)
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        nrm = np.cross(b - a, c - a)
        if np.linalg.norm(nrm) < 1e-12:
            continue
        nrm /= np.linalg.norm(nrm)
        inl = np.abs((P - a) @ nrm) < threshold
        if inl.sum() > best.sum():
            best = inl
    for _ in range(2):
        Q = P[best]
        c = Q.mean(0)
        nrm = np.linalg.svd(Q - c, full_matrices=False)[2][2]
        best = np.abs((P - c) @ nrm) < threshold
    Q = P[best]
    c = Q.mean(0)
    nrm = np.linalg.svd(Q - c, full_matrices=False)[2][2]
    rms = float(np.sqrt((((Q - c) @ nrm) ** 2).mean()))
    return nrm, c, best, rms


def fit_circle_2d(xy, trim=2.5, iters=5):
    """Algebraic (Kasa) circle fit with MAD trimming. Returns centre, radius, inlier mask, RMS."""
    xy = np.asarray(xy, float)
    keep = np.ones(len(xy), bool)
    for _ in range(iters):
        if keep.sum() < 5:
            raise PipelineError("Circle fit: too few points")
        x, y = xy[keep, 0], xy[keep, 1]
        A = np.c_[2 * x, 2 * y, np.ones(len(x))]
        a, b, k = np.linalg.lstsq(A, x * x + y * y, rcond=None)[0]
        r = np.sqrt(max(k + a * a + b * b, 0))
        res = np.abs(np.linalg.norm(xy - [a, b], axis=1) - r)
        mad = np.median(res[keep]) * 1.4826 + 1e-9
        new = res < max(trim * mad, 1e-4)
        if (new == keep).all():
            break
        keep = new
    # Geometric refinement (Gauss-Newton on |p - c| - r): the algebraic fit is biased towards
    # small radii on short, noisy arcs.
    c = np.array([a, b])
    q = xy[keep]
    for _ in range(20):
        dv = q - c
        dist = np.linalg.norm(dv, axis=1) + 1e-12
        J = np.c_[-dv / dist[:, None], -np.ones(len(q))]
        step = np.linalg.lstsq(J, -(dist - r), rcond=None)[0]
        c, r = c + step[:2], r + step[2]
        if np.abs(step).max() < 1e-9:
            break
    res = np.abs(np.linalg.norm(xy - c, axis=1) - r)
    rms = float(np.sqrt((res[keep] ** 2).mean()))
    return c, float(abs(r)), keep, rms


def angular_coverage_deg(xy, centre, inliers, bins=36):
    ang = np.arctan2(xy[inliers, 1] - centre[1], xy[inliers, 0] - centre[0])
    h = np.histogram(ang, bins=bins, range=(-np.pi, np.pi))[0]
    return float((h > 0).sum() * 360.0 / bins)


def fit_cylinder_perpendicular(P, n, step_deg=1.0):
    """Cylinder whose axis is perpendicular to n: 1-D search of the axis direction in that plane."""
    e1, e2 = plane_basis(n)
    best = None
    for th in np.radians(np.arange(0, 180, step_deg)):
        d = np.cos(th) * e1 + np.sin(th) * e2
        u = np.cross(n, d)                   # 2-D frame of the cross-section: (n, u)
        xy = np.c_[P @ n, P @ u]
        try:
            c, r, inl, rms = fit_circle_2d(xy, iters=3)
        except PipelineError:
            continue
        score = np.median(np.abs(np.linalg.norm(xy - c, axis=1) - r))
        if best is None or score < best[0]:
            best = (score, th)
    if best is None:
        raise PipelineError("Cylinder fit failed")
    # Refine around the best direction.
    for th in best[1] + np.radians(np.linspace(-step_deg, step_deg, 21)):
        d = np.cos(th) * e1 + np.sin(th) * e2
        u = np.cross(n, d)
        xy = np.c_[P @ n, P @ u]
        c, r, inl, rms = fit_circle_2d(xy, iters=3)
        score = np.median(np.abs(np.linalg.norm(xy - c, axis=1) - r))
        if score <= best[0]:
            best = (score, th)
    th = best[1]
    d = np.cos(th) * e1 + np.sin(th) * e2
    u = np.cross(n, d)
    xy = np.c_[P @ n, P @ u]
    c, r, inl, rms = fit_circle_2d(xy)
    point = c[0] * n + c[1] * u               # axis point (component along d is zero)
    s = P[inl] @ d
    point = point + d * 0.5 * (np.percentile(s, 2) + np.percentile(s, 98))   # middle of the body
    # Radius stability (bootstrap): a short visible arc gives a poorly conditioned circle.
    rng = np.random.default_rng(0)
    q = xy[inl]
    rs = []
    for _ in range(8):
        try:
            rs.append(fit_circle_2d(q[rng.integers(0, len(q), len(q))], iters=2)[1])
        except PipelineError:
            pass
    r_std = float(np.std(rs)) if rs else float("inf")
    return {"direction": d, "point": point, "radius": r, "radius_std": r_std, "inliers": inl, "rms": rms,
            "coverage_deg": angular_coverage_deg(xy, c, inl),
            "length_extent": float(np.percentile(s, 98) - np.percentile(s, 2))}


def closest_points_between_lines(p1, d1, p2, d2):
    w = p1 - p2
    a, b, c = d1 @ d1, d1 @ d2, d2 @ d2
    d, e = d1 @ w, d2 @ w
    den = a * c - b * b
    if abs(den) < 1e-12:
        raise PipelineError("Stem and flow axes are parallel")
    s = (b * e - c * d) / den
    t = (a * e - b * d) / den
    return p1 + s * d1, p2 + t * d2


def point_line_distance(p, a, d):
    v = p - a
    return float(np.linalg.norm(v - (v @ d) * d))


@dataclass
class AxisParams:
    plane_threshold_m: float = 0.0025
    pivot_offset_m: float = 0.015       # TK-25A: lever tail behind the stem (parameters json)
    min_handle_inliers: int = 80
    min_body_inliers: int = 80
    max_plane_rms_m: float = 0.002
    min_body_coverage_deg: float = 90.0
    max_axis_gap_m: float = 0.010
    max_radius_std_m: float = 0.0015
    origin_method: str = "body_mid"
    expected_lever_length_m: float | None = None
    extra: dict = field(default_factory=dict)


def estimate_ball_valve_axis(body: np.ndarray, handle: np.ndarray, p: AxisParams) -> dict:
    """Stem direction from the lever plane; stem position from the body (origin_method body_mid, the
    default: the stem sits at the middle of a symmetric two-end body) or from the lever tail
    (lever_pivot: tail end + pivot_offset_m, which fails when only part of the lever is observed).
    Both stem lines are always reported, with their disagreement."""
    if len(handle) < 10 or len(body) < 10:
        raise PipelineError(f"Too few labelled points (body {len(body)}, handle {len(handle)}) for an axis estimate")
    if p.origin_method not in ("body_mid", "lever_pivot"):
        raise PipelineError(f"axis.origin_method must be body_mid or lever_pivot, not {p.origin_method}")
    reasons, notes = [], []
    n, c_plane, inl_h, rms_h = fit_plane_ransac(handle, p.plane_threshold_m)
    H = handle[inl_h]
    if (H.mean(0) - body.mean(0)) @ n < 0:
        n = -n                                   # stem axis points from body to lever
    cyl = fit_cylinder_perpendicular(body, n)
    d, bc = cyl["direction"], cyl["point"]

    # Lever direction: first principal axis of the blade inliers inside the plane, pointing to the tip
    # (the observed end farther from the body-centre stem line).
    e1, e2 = plane_basis(n)
    uv = np.c_[(H - c_plane) @ e1, (H - c_plane) @ e2]
    pc = np.linalg.svd(uv - uv.mean(0), full_matrices=False)[2][0]
    l = unit(pc[0] * e1 + pc[1] * e2)
    s = (H - c_plane) @ l
    end_a, end_b = c_plane + np.percentile(s, 1) * l, c_plane + np.percentile(s, 99) * l
    if point_line_distance(end_a, bc, n) > point_line_distance(end_b, bc, n):
        l, end_a, end_b = -l, end_b, end_a
    tail_obs, tip = end_a, end_b

    # Stem line candidates
    piv_lever = tail_obs + p.pivot_offset_m * l
    on_stem_l, origin_l = closest_points_between_lines(piv_lever, n, bc, d)
    gap_lever = float(np.linalg.norm(on_stem_l - origin_l))
    candidates = {
        "body_mid": {"point": bc, "origin": bc, "gap_to_flow_axis_m": 0.0},
        "lever_pivot": {"point": on_stem_l, "origin": origin_l, "gap_to_flow_axis_m": gap_lever},
    }
    chosen = candidates[p.origin_method]
    stem_pt, origin = chosen["point"], chosen["origin"]
    disagreement = point_line_distance(on_stem_l, bc, n)

    # Pivot = where the chosen stem line meets the lever plane; observed lever span from it.
    pivot = stem_pt + ((c_plane - stem_pt) @ n) * n
    sp = (H - pivot) @ l
    span = (float(np.percentile(sp, 1)), float(np.percentile(sp, 99)))
    lever_len = span[1]
    lever_axis_angle = float(np.degrees(np.arccos(np.clip(abs(l @ d), 0, 1))))

    if inl_h.sum() < p.min_handle_inliers:
        reasons.append(f"lever plane inliers {int(inl_h.sum())} < {p.min_handle_inliers}")
    if rms_h > p.max_plane_rms_m:
        reasons.append(f"lever plane RMS {rms_h * 1000:.1f} mm > {p.max_plane_rms_m * 1000:.1f} mm")
    if cyl["inliers"].sum() < p.min_body_inliers:
        reasons.append(f"body cylinder inliers {int(cyl['inliers'].sum())} < {p.min_body_inliers}")
    if cyl["coverage_deg"] < p.min_body_coverage_deg:
        reasons.append(f"body seen over {cyl['coverage_deg']:.0f} deg of its circumference (< {p.min_body_coverage_deg:.0f})")
    if cyl["radius_std"] > max(p.max_radius_std_m, 0.1 * cyl["radius"]):
        reasons.append(f"body radius unstable (bootstrap sd {cyl['radius_std'] * 1000:.1f} mm): too little of the body circumference is seen")
    if p.origin_method == "lever_pivot" and gap_lever > p.max_axis_gap_m:
        reasons.append(f"lever-pivot stem line misses the flow axis by {gap_lever * 1000:.1f} mm")
    if disagreement > p.max_axis_gap_m:
        notes.append(f"lever-tail pivot and body-centre stem lines differ by {disagreement * 1000:.1f} mm "
                     "(lever probably only partly observed)")
    if p.expected_lever_length_m:
        frac = (span[1] - max(span[0], 0.0)) / p.expected_lever_length_m
        if frac < 0.6:
            notes.append(f"lever observed over {frac:.0%} of its expected length")
    return {
        "status": "ok" if not reasons else "weak",
        "reasons": reasons, "notes": notes, "origin_method": p.origin_method,
        "stem_axis": {"point": stem_pt, "direction": n,
                      "convention": "unit vector from body towards the lever (right-hand rule gives the turning sense)"},
        "origin_ball_centre": origin,
        "stem_line_candidates": {k: {"point": v["point"], "gap_to_flow_axis_m": v["gap_to_flow_axis_m"]} for k, v in candidates.items()},
        "stem_line_disagreement_m": disagreement,
        "pivot_on_lever": pivot, "lever_tip": tip, "lever_tail_observed": tail_obs,
        "lever_direction": l, "lever_length_from_pivot_m": lever_len, "lever_observed_span_m": span,
        "lever_to_flow_axis_angle_deg": lever_axis_angle,
        "flow_axis": {"point": bc, "direction": d},
        "body_radius_m": cyl["radius"], "body_length_extent_m": cyl["length_extent"],
        "residuals": {"lever_plane_rms_m": rms_h, "lever_plane_inliers": int(inl_h.sum()), "handle_points": len(handle),
                      "body_circle_rms_m": cyl["rms"], "body_inliers": int(cyl["inliers"].sum()), "body_points": len(body),
                      "body_coverage_deg": cyl["coverage_deg"], "body_radius_bootstrap_sd_m": cyl["radius_std"],
                      "stem_to_flow_axis_gap_m": chosen["gap_to_flow_axis_m"]},
        "params": p.__dict__,
        "handle_inlier_mask": inl_h,
    }


def compare_with_reference(est: dict, T_ref: np.ndarray, phi_ref_deg: float | None = None) -> dict:
    """Errors against a reference valve pose (valve frame: x flow, z stem towards handle, origin ball centre)."""
    R, t = T_ref[:3, :3], T_ref[:3, 3]
    n = np.asarray(est["stem_axis"]["direction"])
    o = np.asarray(est["origin_ball_centre"])
    sp = np.asarray(est["stem_axis"]["point"])
    d = np.asarray(est["flow_axis"]["direction"])
    out = {
        "stem_direction_error_deg": float(np.degrees(np.arccos(np.clip(n @ R[:, 2], -1, 1)))),
        "flow_axis_error_deg": float(np.degrees(np.arccos(np.clip(abs(d @ R[:, 0]), 0, 1)))),
        "origin_error_m": float(np.linalg.norm(o - t)),
        "reference_origin_to_estimated_stem_line_m": point_line_distance(t, sp, n),
    }
    if phi_ref_deg is not None:
        ref_angle = float(np.degrees(np.arccos(abs(np.cos(np.radians(phi_ref_deg))))))
        out["lever_to_flow_axis_angle_ref_deg"] = ref_angle
        out["lever_to_flow_axis_angle_error_deg"] = abs(est["lever_to_flow_axis_angle_deg"] - ref_angle)
    return out
