"""Task-oriented contact candidates on a ball-valve lever (geometry only).

Candidates are points on the observed lever surface at positions along the lever. For each:
lever arm r = distance to the stem axis; turning direction = n x (p - foot) / r (positive sense by
the right-hand rule about n; reverse it to turn the other way). For a tangential force F the ideal
axial torque is r F: a torque relationship, not the valve's real required or safe torque.
Clearance is the distance to the nearest body/background point (not a gripper collision check).
Collision, gripper fit and IK stay UNCHECKED unless their inputs exist; unknown criteria are left
out and the remaining weights renormalised, and the basis is recorded with every score.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import PipelineError


@dataclass
class ContactParams:
    n_positions: int = 8
    hub_margin_m: float = 0.020        # keep clear of the stem nut / hub
    tip_margin_m: float = 0.005
    slab_m: float = 0.008
    min_support: int = 15
    support_ref: int = 40
    clearance_ref_m: float = 0.030
    min_clearance_m: float = 0.005
    max_unknown_fraction: float = 0.5
    neighbourhood_m: float = 0.010
    w_clearance: float = 0.30
    w_accessibility: float = 0.25
    w_kinematic: float = 0.25
    w_confidence: float = 0.20
    gripper_max_opening_m: float | None = None


def _min_dist(p, Q, chunk=200000):
    if len(Q) == 0:
        return np.inf, -1
    best, idx = np.inf, -1
    for s in range(0, len(Q), chunk):
        d = np.linalg.norm(Q[s:s + chunk] - p, axis=1)
        k = int(d.argmin())
        if d[k] < best:
            best, idx = float(d[k]), s + k
    return best, idx


def lever_candidates(xyz, labels, agreement, axis: dict, p: ContactParams):
    n = np.asarray(axis["stem_axis"]["direction"], float)
    o = np.asarray(axis["stem_axis"]["point"], float)
    l = np.asarray(axis["lever_direction"], float)
    pivot = np.asarray(axis["pivot_on_lever"], float)
    L = float(axis["lever_length_from_pivot_m"])
    H = xyz[labels == 2]
    Ha = agreement[labels == 2]
    # Obstacles = points labelled body or background. Unknown points are often unlabelled parts of
    # the lever itself; they are handled by the unknown-fraction rule instead.
    other = (labels == 0) | (labels == 1)
    O, Olab = xyz[other], labels[other]
    if len(H) < p.min_support:
        raise PipelineError(f"Only {len(H)} handle points: no contact candidates")
    span = axis.get("lever_observed_span_m") or [0.0, L]
    s_lo, s_hi = max(p.hub_margin_m, float(span[0]) + p.tip_margin_m), float(span[1]) - p.tip_margin_m
    if s_hi <= s_lo:
        raise PipelineError(f"Observed lever span {span[0] * 1000:.0f}-{span[1] * 1000:.0f} mm leaves no room "
                            "outside the hub and end margins")
    s_all = (H - pivot) @ l
    w_dir = np.cross(n, l)
    out = []
    for k, s in enumerate(np.linspace(s_lo, s_hi, p.n_positions)):
        rec = {"id": k + 1, "s_along_lever_m": float(s), "reject": []}
        loc = np.abs(s_all - s) < p.slab_m / 2
        rec["support_points"] = int(loc.sum())
        if loc.sum() < p.min_support:
            rec["reject"].append("insufficient observed surface")
            rec.update({"position": (pivot + s * l).tolist(), "observed": False})
            out.append(rec)
            continue
        P = H[loc]
        pos = np.median(P, axis=0)
        foot = o + ((pos - o) @ n) * n
        rvec = pos - foot
        r = float(np.linalg.norm(rvec))
        tang = np.cross(n, rvec) / max(r, 1e-9)
        width = float(np.percentile(P @ w_dir, 95) - np.percentile(P @ w_dir, 5))
        thick = float(np.percentile(P @ n, 95) - np.percentile(P @ n, 5))
        clear, j = _min_dist(pos, O)
        near = np.linalg.norm(xyz - pos, axis=1) < p.neighbourhood_m
        unk = float((labels[near] == -1).mean()) if near.any() else 1.0
        if clear < p.min_clearance_m:
            rec["reject"].append(f"non-lever point {clear * 1000:.1f} mm away")
        if unk > p.max_unknown_fraction:
            rec["reject"].append(f"{unk:.0%} unknown points nearby")
        C = min(clear / p.clearance_ref_m, 1.0) if np.isfinite(clear) else 1.0
        A = float(np.clip(r / L, 0, 1)) if L > 0 else 0.0
        Q = min(loc.sum() / p.support_ref, 1.0) * float(np.mean(Ha[loc]))
        K = None                                    # no IK / reachability model available
        terms = {"C": (p.w_clearance, C), "A": (p.w_accessibility, A), "K": (p.w_kinematic, K), "Q": (p.w_confidence, Q)}
        avail = {k_: wv for k_, wv in terms.items() if wv[1] is not None}
        score = sum(w * v for w, v in avail.values()) / sum(w for w, _ in avail.values())
        jaw = "unchecked"
        if p.gripper_max_opening_m:
            jaw = "pass" if min(width, thick) <= p.gripper_max_opening_m else "fail"
            if jaw == "fail":
                rec["reject"].append("lever wider than the gripper opening")
        rec.update({
            "observed": True, "position": pos.tolist(), "lever_arm_m": r,
            "turn_direction_positive": tang.tolist(), "turn_direction_negative": (-tang).tolist(),
            "ideal_torque_per_newton_Nm": r,
            "local_width_m": width, "local_thickness_m": thick,
            "clearance_m": clear, "nearest_obstacle_label": int(Olab[j]) if j >= 0 else None,
            "unknown_fraction_nearby": unk,
            "C_clearance": C, "A_lever_arm_ratio": A, "K_kinematic": K, "Q_confidence": Q,
            "score": float(score), "score_basis": "+".join(avail) + " (renormalised; K unchecked)",
            "gripper_fit": jaw, "collision_check": "unchecked (no gripper model)", "ik_check": "unchecked",
        })
        out.append(rec)
    ok = [c for c in out if c["observed"] and not c["reject"]]
    for rank, c in enumerate(sorted(ok, key=lambda c: -c["score"]), 1):
        c["rank"] = rank
    return out
