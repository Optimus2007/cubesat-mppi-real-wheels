"""Make the 3 charts in results/ from results/*.json and the run series in scratch/runs.

    python sim/charts.py [--runs scratch/runs] [--example c_cf/00]
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as onp  # noqa: E402

LQR_C, MPPI_C = "#257de0", "#f47230"  # validated categorical slots 1-2
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 150})
STYLE = {"lqr": dict(color=LQR_C, lw=1.6, ls="-", label="LQR (example)"),
         "mppi": dict(color=MPPI_C, lw=1.6, ls="--", label="MPPI")}


def slew_chart(runs, ex, out):
    s, i = ex.split("/")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, gridspec_kw={"hspace": 0.12})
    meta = None
    for c in ("lqr", "mppi"):
        d = onp.load(os.path.join(runs, s, f"{c}_{i}.npz"))
        meta = json.loads(open(os.path.join(runs, s, f"{c}_{i}.json")).read().strip().splitlines()[-1])
        a1.semilogy(d["t"], onp.maximum(d["err"], 1e-3), **STYLE[c])
        hp = onp.abs(d["h"]).max(1) / 10.8e-3 * 100
        a2.plot(d["t"], hp, **STYLE[c])
        a1.annotate(STYLE[c]["label"], (d["t"][-1], max(d["err"][-1], 1e-3)), xytext=(4, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=8)
    a1.axhline(2.0, color=INK2, lw=1, ls=":")
    a1.text(60, 2.4, "MinXSS requirement 2°", color=INK2, fontsize=8)
    a1.set_ylabel("pointing error (deg, log)")
    a2.axhline(100, color=INK2, lw=1, ls=":")
    a2.text(60, 102, "wheel momentum capacity 10.8 mNms", color=INK2, fontsize=8)
    a2.set_ylabel("largest wheel |h|\n(% of capacity)")
    a2.set_ylim(0, 115)
    a2.set_xlabel("time (s); slew commanded at 10 s")
    a1.legend(frameon=False, loc="upper right", fontsize=8)
    h0 = "preloaded to 75 %" if any(meta["h0"]) else "starting empty"
    a1.set_title(f"{meta['slew_deg']:.0f}° slew about body ({','.join(f'{v:g}' for v in meta['slew_axis'])}), "
                 f"CubeWheel Medium wheels {h0}"
                 + (", torque clipped first" if meta.get("cutoff") == "clipfirst" else ""), fontsize=9, color=INK, loc="left")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def scorecard(summary, out):
    sets = [k for k in ("a", "b", "c", "c_cf") if k in summary]
    names = {"a": "20 random attitudes", "b": "8 slews of 90°", "c": "8 slews, wheels at 75 %",
             "c_cf": "same, torque clipped first"}
    metrics = [("meets requirement\n(% of runs)", lambda s: 100 * s["meets_requirement"] / s["n_runs"]),
               ("time at torque limit\n(s, mean per 180 s run)", lambda s: s["t_at_torque_limit_s"]["mean"]),
               ("hit momentum\nsaturation (% of runs)", lambda s: 100 * s["runs_hit_momentum_saturation"] / s["n_runs"])]
    fig, axs = plt.subplots(1, 3, figsize=(7.8, 3.0), sharey=True, gridspec_kw={"wspace": 0.12})
    y = onp.arange(len(sets))
    for ax, (title, f) in zip(axs, metrics):
        for j, c in enumerate(("lqr", "mppi")):
            v = [f(summary[k][c]) for k in sets]
            ax.barh(y + (j - 0.5) * 0.36, v, height=0.32, color=STYLE[c]["color"], edgecolor="white", lw=1,
                    label=STYLE[c]["label"], hatch=None if c == "lqr" else "///")
            for yy, vv in zip(y + (j - 0.5) * 0.36, v):
                ax.text(vv, yy, f" {vv:.0f}", va="center", fontsize=7, color=INK)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(1, ax.get_xlim()[1] * 1.18))
    axs[0].set_yticks(y, [names[k] for k in sets])
    axs[0].invert_yaxis()
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.08))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def timing_chart(timing, out):
    rows = sorted(timing["runs"], key=lambda r: r["plan_us_median"])
    labels = [f"{r['impl']} · {'Mac (macOS)' if r['measured_on'].startswith('Apple') else 'Linux arm64 VM'}"
              for r in rows]
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    y = onp.arange(len(rows))
    ax.barh(y, [r["plan_us_median"] / 1000 for r in rows], height=0.55, color=MPPI_C, edgecolor="white")
    for yy, r in zip(y, rows):
        ax.text(r["plan_us_median"] / 1000, yy, f"  {r['plan_us_median'] / 1000:.2f} ms", va="center", fontsize=7, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8), zorder=5)
    ax.set_xlim(0, 112)
    for xv, t in ((1000 / 120, "one 120 Hz control tick, 8.33 ms"), (100, "MPPI plan period, 100 ms")):
        ax.axvline(xv, color=INK2, lw=1, ls=":")
        ax.text(xv, len(rows) - 0.4, " " + t, fontsize=7, color=INK2, va="bottom")
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("one MPPI plan, median wall time (ms), single thread, all on an Apple M2")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="scratch/runs")
    ap.add_argument("--example", default="c_cf/00")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    slew_chart(a.runs, a.example, "results/chart_slew.png")
    scorecard(json.load(open("results/summary.json")), "results/chart_scorecard.png")
    if os.path.exists("results/timing.json"):
        timing_chart(json.load(open("results/timing.json")), "results/chart_timing.png")
    print("charts written")
