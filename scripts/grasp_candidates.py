#!/usr/bin/env python3
"""Contact candidate generation: task-oriented contact candidates on the lever for turning it about the stem axis.

Geometry only: positions on the observed lever surface, the lever arm, the turning direction and
provisional scores. Gripper collision and IK stay UNCHECKED (no gripper model or IK is used), so
no candidate is verified or force-aware, and nothing is executed.

Outputs: results/candidates.csv, results/candidates.json, results/candidates_markers.ply,
         results/gate5_candidates.png (the result figure)
Usage: python scripts/grasp_candidates.py --config config.yaml
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vrp.config import PipelineError, load_config, main_guard, path, read_json, write_json  # noqa: E402
from vrp.contacts import ContactParams, lever_candidates  # noqa: E402
from vrp.io import write_ply  # noqa: E402


def figure(out_png, xyz, labels, axis, cands):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[INFO] matplotlib missing: figure skipped")
        return
    o = np.asarray(axis["origin_ball_centre"])
    z = np.asarray(axis["stem_axis"]["direction"])
    x = np.asarray(axis["flow_axis"]["direction"])
    F = np.stack([x, np.cross(z, x), z])
    tf = lambda P: (np.atleast_2d(P) - o) @ F.T * 1000.0
    near = np.linalg.norm(xyz - o, axis=1) < 0.15
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    for lab, col, name in ((0, "0.8", "background"), (-1, "#d000d0", "unknown"), (1, "#f0a000", "body"), (2, "#00a000", "handle")):
        P = tf(xyz[near & (labels == lab)])
        if len(P):
            ax.scatter(P[:, 0], P[:, 1], s=1, c=col, label=name, zorder=1 if lab <= 0 else 2)
    ax.plot(0, 0, "r+", ms=16, mew=2.5, label="stem axis (into page)", zorder=5)
    ok = [c for c in cands if c.get("rank")]
    if ok:
        sc = np.array([c["score"] for c in ok])
        P = tf(np.array([c["position"] for c in ok]))
        T = np.array([c["turn_direction_positive"] for c in ok]) @ F.T
        h = ax.scatter(P[:, 0], P[:, 1], c=sc, cmap="viridis", vmin=0, vmax=1, s=70, edgecolors="k", zorder=6,
                       label="candidate (geometry only)")
        ax.quiver(P[:, 0], P[:, 1], T[:, 0], T[:, 1], color="k", scale=12, width=0.004, zorder=7)
        for c, q in zip(ok, P):
            ax.annotate(f"#{c['rank']}", (q[0] + 3, q[1] + 3), fontsize=8, zorder=8)
        fig.colorbar(h, ax=ax, label="provisional score (C, A, Q; IK unchecked)", shrink=0.7)
    rej = [c for c in cands if not c.get("rank")]
    if rej:
        P = tf(np.array([c["position"] for c in rej]))
        ax.scatter(P[:, 0], P[:, 1], marker="x", c="r", s=50, zorder=6, label="rejected")
    ax.set_title("Contact candidates for turning the lever (view along the stem axis)\narrows: positive turning sense", fontsize=10)
    ax.set_xlabel("flow axis (mm)")
    ax.set_ylabel("mm")
    ax.axis("equal")
    ax.grid(alpha=0.3)
    lg = ax.legend(fontsize=7, loc="lower left")
    for h in getattr(lg, "legend_handles", None) or getattr(lg, "legendHandles", []):
        if hasattr(h, "set_sizes"):
            h.set_sizes([25])
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    res = path(cfg, "results")
    axis = read_json(res / "axis.json")
    if axis.get("units") != "m":
        raise PipelineError("Contact candidates need a metric axis estimate (estimate_axis.py)")
    z = np.load(res / "fusion_votes.npz")
    xyz, labels, agreement = z["xyz"].astype(float), z["labels"], z["agreement"]
    gc = cfg.get("grasp", {}) or {}
    p = ContactParams(**{k: v for k, v in gc.items() if k in ContactParams.__dataclass_fields__})
    cands = lever_candidates(xyz, labels, agreement, axis, p)
    write_json(res / "candidates.json", {"params": p.__dict__, "frame": axis.get("frame"), "units": "m",
                                         "axis_status": axis.get("status"), "candidates": cands,
                                         "note": "Geometry-only candidates; not force-aware, not executed, collision and IK unchecked."})
    cols = ["id", "rank", "observed", "s_along_lever_m", "lever_arm_m", "score", "score_basis", "C_clearance",
            "A_lever_arm_ratio", "K_kinematic", "Q_confidence", "support_points", "clearance_m",
            "unknown_fraction_nearby", "local_width_m", "local_thickness_m", "gripper_fit", "collision_check", "ik_check"]
    with open(res / "candidates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols + ["x_m", "y_m", "z_m", "turn_pos_x", "turn_pos_y", "turn_pos_z", "reject_reasons"])
        for c in cands:
            pos = c["position"]
            t = c.get("turn_direction_positive") or ["", "", ""]
            w.writerow([c.get(k, "") if c.get(k) is not None else "" for k in cols] + list(pos) + list(t) + ["; ".join(c["reject"])])
    ok = [c for c in cands if c.get("rank")]
    mk, mc = [], []
    for c in cands:
        pos = np.array(c["position"])
        ball = pos + np.random.default_rng(c["id"]).normal(scale=0.0015, size=(60, 3))
        mk.append(ball)
        mc.append(np.tile((0, 0, 255) if c.get("rank") == 1 else ((0, 160, 255) if c.get("rank") else (255, 0, 0)), (60, 1)))
        if c.get("rank"):
            arrow = pos + np.outer(np.linspace(0, 0.02, 20), c["turn_direction_positive"])
            mk.append(arrow)
            mc.append(np.tile((0, 0, 0), (20, 1)))
    write_ply(res / "candidates_markers.ply", np.vstack(mk), np.vstack(mc))
    figure(res / "gate5_candidates.png", xyz, labels, axis, cands)
    print(f"Contact candidates: {len(cands)} positions along the lever, {len(ok)} kept, {len(cands) - len(ok)} rejected "
          f"(geometry only; collision and IK unchecked)")
    for c in sorted(ok, key=lambda c: c["rank"]):
        print(f"  #{c['rank']}: s={c['s_along_lever_m'] * 1000:.0f} mm, lever arm {c['lever_arm_m'] * 1000:.0f} mm, "
              f"score {c['score']:.2f} [{c['score_basis']}], clearance {c['clearance_m'] * 1000:.0f} mm")
    for c in cands:
        if c["reject"]:
            print(f"  rejected id {c['id']} (s={c['s_along_lever_m'] * 1000:.0f} mm): {'; '.join(c['reject'])}")
    print(f"  outputs: {res / 'candidates.csv'}, {res / 'gate5_candidates.png'}")
    return 0 if ok else 3


if __name__ == "__main__":
    main_guard(main)
