#!/usr/bin/env python3
"""Experiment 4: geometric accuracy of the RGB-only dense reconstruction against the TK-25A CAD model.

The CAD model (Valve_Pipeline/models/TK-25A, metres, valve frame) is placed at the RGB-D reference
pose (calibration/valve_gt_<session>.txt: T_base_valve and handle angle). Distances are measured in
the robot base frame, in which the RGB-only cloud was scaled by the arm's camera poses (not by any
valve dimension).

Two conditions are reported:
  A  at_reference_pose  CAD at the RGB-D reference pose. The error includes the reference's own
                        pose error (stated sigma in its file) and the RGB alignment error.
  B  after_rigid_icp    CAD rigidly refined onto the RGB labelled points (trimmed point-to-point
                        ICP, CAD shape unchanged). Residual = shape error only (optimistic: the
                        fit is allowed to absorb pose error). The size of the refinement is reported.
Metrics: accuracy (cloud -> CAD surface distance: median, mean, RMS, 90th percentile, share
<= 2 mm / 5 mm) per part, and completeness (share of the CAD outer surface with a reconstructed
point within 2 mm / 5 mm). Internal surfaces (bore, threads) are excluded from completeness.
CAD dimensions marked ASSUMED in TK-25A_parameters.json limit how small an error can be shown.

Usage: python scripts/experiments/cad_accuracy.py --config config.yaml [--out experiments/R01/cad_accuracy]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_common import load_config, path, read_reference, resolve  # noqa: E402


def read_mesh_ply(p):
    """ASCII or binary-little-endian PLY with float xyz vertices and polygon faces -> (V, F triangles)."""
    with open(p, "rb") as f:
        hdr = []
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            hdr.append(line)
            if line == "end_header":
                break
        nv = int(next(l.split()[2] for l in hdr if l.startswith("element vertex")))
        nf = int(next(l.split()[2] for l in hdr if l.startswith("element face")))
        if not any(l.startswith("format ascii") for l in hdr):
            raise SystemExit(f"{p}: only ASCII mesh PLY is handled here")
        rows = f.read().decode("ascii").split("\n")
    V = np.array([[float(x) for x in rows[i].split()[:3]] for i in range(nv)])
    tris = []
    for r in rows[nv:nv + nf]:
        t = [int(x) for x in r.split()]
        idx = t[1:1 + t[0]]
        tris += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
    return V, np.array(tris)


def sample_surface(V, F, spacing=0.0005, seed=0):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = int(np.ceil(area.sum() / spacing ** 2))
    rng = np.random.default_rng(seed)
    tri = rng.choice(len(F), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[tri] + u[:, None] * (b[tri] - a[tri]) + v[:, None] * (c[tri] - a[tri])


def rot_z(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])


def apply(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


def stats(d):
    d = np.asarray(d)
    if len(d) == 0:
        return {"n": 0}
    return {"n": int(len(d)), "median_mm": 1000 * float(np.median(d)), "mean_mm": 1000 * float(d.mean()),
            "rms_mm": 1000 * float(np.sqrt((d ** 2).mean())), "p90_mm": 1000 * float(np.percentile(d, 90)),
            "share_le_2mm": float((d <= 0.002).mean()), "share_le_5mm": float((d <= 0.005).mean())}


def icp(src, dst, T0, iters=60, trim=0.9):
    """Rigid trimmed point-to-point ICP moving src (CAD samples) onto dst (RGB points)."""
    tree = cKDTree(dst)
    T = T0.copy()
    for _ in range(iters):
        S = apply(T, src)
        d, j = tree.query(S)
        keep = d <= np.quantile(d, trim)
        A, B = S[keep], dst[j[keep]]
        ca, cb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        dT = np.eye(4)
        dT[:3, :3], dT[:3, 3] = R, cb - R @ ca
        T = dT @ T
        if np.linalg.norm(dT[:3, 3]) < 1e-6 and np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)) < 1e-6:
            break
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--cad-dir", default=None, help="default: <Valve_Pipeline>/models/TK-25A next to the reference file")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(a.out) if a.out else path(cfg, "results").parent / "experiments" / "R01" / "cad_accuracy"
    out.mkdir(parents=True, exist_ok=True)
    ref_file = resolve(cfg, cfg["reference"]["valve_gt"])
    T_bv, phi = read_reference(ref_file)
    cad_dir = Path(a.cad_dir) if a.cad_dir else ref_file.parent.parent / "models" / "TK-25A"
    Vb, Fb = read_mesh_ply(cad_dir / "TK-25A_body.ply")
    Vl, Fl = read_mesh_ply(cad_dir / "TK-25A_lever.ply")
    Sb, Sl0 = sample_surface(Vb, Fb), sample_surface(Vl, Fl)
    # outer surface only for completeness: drop bore and thread faces (closer than 15.5 mm to the flow axis
    # inside the body; the hex across flats is 38 mm, the thread minor diameter 30.3 mm)
    outer_b = np.hypot(Sb[:, 1], Sb[:, 2]) > 0.0155

    z = np.load(path(cfg, "results") / "fusion_votes.npz")
    X, L = z["xyz"].astype(float), z["labels"]
    Pb, Pl = X[L == 1], X[L == 2]

    # Handle-angle sign: the convention is not written in the reference file, so both are tested on the
    # lever points and the one with the smaller median distance is used (they differ by ~160 deg).
    sign_test = {}
    for s in (+1, -1):
        Sl = Sl0 @ rot_z(s * phi).T
        d = cKDTree(apply(T_bv, Sl)).query(Pl)[0]
        sign_test[s] = float(np.median(d))
    s_best = min(sign_test, key=sign_test.get)
    Sl = Sl0 @ rot_z(s_best * phi).T
    outer_l = np.ones(len(Sl), bool)

    def evaluate(T):
        Wb, Wl = apply(T, Sb), apply(T, Sl)
        tb, tl = cKDTree(Wb), cKDTree(Wl)
        res = {"accuracy_body": stats(tb.query(Pb)[0]), "accuracy_lever": stats(tl.query(Pl)[0])}
        tall = cKDTree(np.vstack([Wb, Wl]))
        res["accuracy_body_and_lever"] = stats(tall.query(np.vstack([Pb, Pl]))[0])
        # completeness against all non-background reconstructed points near the valve (labels 1, 2, -1)
        near = X[np.isin(L, [1, 2, -1])]
        tr = cKDTree(near)
        for nm, W, m in (("body", Wb, outer_b), ("lever", Wl, outer_l)):
            d = tr.query(W[m])[0]
            res[f"completeness_{nm}"] = {"share_le_2mm": float((d <= 0.002).mean()),
                                         "share_le_5mm": float((d <= 0.005).mean()), "cad_samples": int(m.sum())}
        return res, (tb.query(Pb)[0], tl.query(Pl)[0])

    resA, dA = evaluate(T_bv)
    T_icp = icp(np.vstack([Sb[outer_b], Sl]), np.vstack([Pb, Pl]), T_bv)
    resB, dB = evaluate(T_icp)
    dT = np.linalg.inv(T_bv) @ T_icp
    move = {"translation_mm": 1000 * float(np.linalg.norm(T_icp[:3, 3] - T_bv[:3, 3])),
            "rotation_deg": float(np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1)))),
            "stem_axis_change_deg": float(np.degrees(np.arccos(np.clip(T_icp[:3, 2] @ T_bv[:3, 2], -1, 1))))}
    ref_hdr = {l.split(":")[0].strip(): l.split(":", 1)[1].strip() for l in ref_file.read_text().splitlines()
               if ":" in l and l.split(":")[0].strip() in ("sigma_t_mm", "sigma_R_deg")}
    summary = {"reference_file": ref_file.name, "reference_sigma": ref_hdr, "handle_angle_deg": phi,
               "handle_angle_sign_used": s_best, "handle_angle_sign_test_median_mm": {str(k): 1000 * v for k, v in sign_test.items()},
               "points": {"body": int(len(Pb)), "lever": int(len(Pl))},
               "A_at_reference_pose": resA, "B_after_rigid_icp": resB, "icp_refinement_of_reference": move,
               "notes": ["Distances in the robot base frame; RGB scale from arm camera poses, never from valve size.",
                         "CAD dimensions marked ASSUMED (hex length, centre body diameter, plate thickness, grip shape) "
                         "bound the attainable accuracy.",
                         "Condition B lets the CAD pose absorb error, so its residual is a lower bound on shape error."]}
    json.dump(summary, open(out / "cad_accuracy.json", "w"), indent=2)
    with open(out / "cad_accuracy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "part", "metric", "value"])
        for cond, r in (("A_at_reference_pose", resA), ("B_after_rigid_icp", resB)):
            for k, v in r.items():
                for m, x in v.items():
                    w.writerow([cond, k, m, x])
    np.savez_compressed(out / "cad_distances.npz", body_A=dA[0], lever_A=dA[1], body_B=dB[0], lever_B=dB[1],
                        Pb=Pb, Pl=Pl, T_ref=T_bv, T_icp=T_icp)
    for cond, r in (("A at reference pose", resA), ("B after rigid ICP", resB)):
        print(cond)
        for part in ("body", "lever"):
            s = r[f"accuracy_{part}"]
            c = r[f"completeness_{part}"]
            print(f"  {part:5s}: median {s['median_mm']:.2f} mm, RMS {s['rms_mm']:.2f}, p90 {s['p90_mm']:.2f}, "
                  f"<=2mm {s['share_le_2mm']:.0%}, <=5mm {s['share_le_5mm']:.0%}; completeness <=2mm {c['share_le_2mm']:.0%}, <=5mm {c['share_le_5mm']:.0%}")
    print("ICP moved the reference by", {k: round(v, 2) for k, v in move.items()})
    print("handle sign test (median lever distance, mm):", {k: round(1000 * v, 1) for k, v in sign_test.items()})


if __name__ == "__main__":
    main()
