#!/usr/bin/env python3
"""Experiments 1-2: summarise runs.csv into tables and figures.

Failed runs stay in every table and are drawn as crosses at the top of each panel; nothing is
dropped. Errors are against the RGB-D reference (CAD fitted to depth; its own stated sigma is
4.3 mm / 1.0 deg), so they are disagreement with that reference, not absolute truth.

Usage: python scripts/experiments/summarise_view_subsets.py [--table experiments/R01/view_subsets/runs.csv]
Outputs next to the table: view_count_summary.csv, arc_summary.csv, view_count.png, arc_coverage.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
METRICS = ["registered_frac", "stem_err_deg", "ref_origin_to_stem_line_mm", "flow_err_deg", "lever_length_err_mm",
           "body_diameter_err_mm", "cad_body_median_mm", "cad_lever_median_mm", "contacts_kept", "t_total_s"]
ARC_COL = {"narrow": "#c0392b", "medium": "#e69f00", "wide": "#0072b2"}


def style():
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "axes.titlelocation": "left"})


def prep(df):
    df = df.copy()
    df["completed"] = df["completed"].astype(str).str.lower().eq("true")
    for c in df.columns:
        if c not in ("id", "experiment", "arc", "position", "axis_status", "axis_reasons", "completed"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["registered_frac"] = df["registered"] / df["n"]
    tcols = [c for c in df.columns if c.startswith("t_") and c.endswith("_s") and c[2:-2] in
             ("colmap", "align", "known_poses", "fuse", "axis", "contacts")]
    df["t_total_s"] = df[tcols].sum(axis=1, min_count=1)
    df["axis_ok"] = df["axis_status"].eq("ok")
    return df


def summary(df, key):
    g = df.groupby(key)
    out = g.agg(runs=("id", "count"), completed=("completed", "sum"), axis_ok=("axis_ok", "sum"),
                azimuth_span_deg=("azimuth_span_deg", "mean"))
    for m in METRICS:
        if m in df:
            out[f"{m}_mean"] = g[m].mean()
            out[f"{m}_sd"] = g[m].std()
            out[f"{m}_min"] = g[m].min()
            out[f"{m}_max"] = g[m].max()
    return out.reset_index()


def panel(ax, x, y, ok, fail_y, color="k", label=None, real_fail=False):
    """Filled dots = run reached a valid result; crosses = failed run, drawn at its real value when the
    metric exists for failures (registration, time) and otherwise in a band at the top of the panel."""
    good = ok & np.isfinite(y)
    ax.scatter(x[good], y[good], s=14, c=color, alpha=0.75, label=label, zorder=3)
    bad = ~ok
    if bad.any():
        yy = np.where(np.isfinite(y[bad]), y[bad], fail_y) if real_fail else np.full(bad.sum(), fail_y)
        ax.scatter(x[bad], yy, marker="x", s=22, c=color, zorder=3)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", default=str(REPO / "experiments" / "R01" / "view_subsets" / "runs.csv"))
    a = ap.parse_args()
    table = Path(a.table)
    df = prep(pd.read_csv(table))
    out = table.parent
    style()
    vc, arc = df[df.experiment == "view_count"], df[df.experiment == "arc"]
    if len(vc):
        summary(vc, "n").to_csv(out / "view_count_summary.csv", index=False)
    if len(arc):
        summary(arc, "arc").to_csv(out / "arc_summary.csv", index=False)

    specs = [("registered_frac", "images registered (share)", 1.08, (0, 1.12)),
             ("stem_err_deg", "stem direction error (deg)", None, None),
             ("ref_origin_to_stem_line_mm", "stem line error (mm)", None, None),
             ("t_total_s", "pipeline time (s)", None, None)]

    if len(vc):
        fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.2), constrained_layout=True)
        for ax, (m, lab, fy, lim), letter in zip(axs, specs, "abcd"):
            y = vc[m].to_numpy(float)
            okm = vc["completed"].to_numpy() & vc["axis_ok"].to_numpy()
            real = m in ("registered_frac", "t_total_s")
            top = np.nanmax(y[okm]) * 1.15 if np.isfinite(y[okm]).any() else 1
            panel(ax, vc["n"].to_numpy(float), y, okm, fy if fy else top, real_fail=real)
            means = vc[okm].groupby("n")[m].mean()  # mean of valid runs only; failures are counted in the table
            ax.plot(means.index, means.values, "-", c="0.5", lw=1, zorder=2)
            ax.set_xlabel("images used")
            ax.set_ylabel(lab)
            ax.set_xticks([8, 16, 24, 32, 48, 62])
            if lim:
                ax.set_ylim(*lim)
            else:
                ax.set_ylim(0, top * 1.08)
            ax.text(-0.3, 1.05, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
        fig.savefig(out / "view_count.png")
        plt.close(fig)

    if len(arc):
        fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.2), constrained_layout=True)
        for ax, (m, lab, fy, lim), letter in zip(axs, specs, "abcd"):
            y_all = arc[m].to_numpy(float)
            okm_all = arc["completed"].to_numpy() & arc["axis_ok"].to_numpy()
            top = np.nanmax(y_all[okm_all]) * 1.15 if np.isfinite(y_all[okm_all]).any() else 1
            for k, col in ARC_COL.items():
                s = arc[arc.arc == k]
                if not len(s):
                    continue
                okm = s["completed"].to_numpy() & s["axis_ok"].to_numpy()
                panel(ax, s["azimuth_span_deg"].to_numpy(float), s[m].to_numpy(float), okm, fy if fy else top, col,
                      label=k if letter == "a" else None, real_fail=m in ("registered_frac", "t_total_s"))
            ax.set_xlabel("azimuth span (deg)")
            ax.set_ylabel(lab)
            if lim:
                ax.set_ylim(*lim)
            else:
                ax.set_ylim(0, top * 1.08)
            ax.text(-0.3, 1.05, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
        axs[0].legend(loc="lower right", title="16 images", title_fontsize=8)
        fig.savefig(out / "arc_coverage.png")
        plt.close(fig)
    cols = ["id", "n", "registered", "axis_status", "stem_err_deg", "ref_origin_to_stem_line_mm", "contacts_kept", "t_total_s"]
    print(df[[c for c in cols if c in df]].to_string(index=False))
    print(f"\nSaved summaries and figures in {out}")


if __name__ == "__main__":
    main()
