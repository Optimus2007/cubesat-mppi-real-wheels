"""Compare LQR, MPPI and the hybrid: results/hybrid.json, results/chart_hybrid.png and the README table.

    python sim/hybrid_report.py

Reads scratch/runs_hybrid (and _1000hz) for all three controllers, and the _state folders for the
second handoff rule (see README for the commands that make them).
"""
import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from aggregate import load  # noqa: E402
from charts import INK, STYLE  # noqa: E402

STATE = "hybrid_state"
SETS = [("a", "", "(a) 20 random attitudes"), ("b", "", "(b) 8 slews of 90°"),
        ("c", "", "(c) as b, wheels at 75 %"), ("c_cf", "", "(c*) as c, torque clipped first"),
        ("b", "_1000hz", "(b) at 1000 Hz")]
NAMES = {"lqr": "LQR", "mppi": "MPPI", "hybrid": "hybrid, 30 s handoff", STATE: "hybrid, 5° and 0.5°/s handoff"}
KEYS = ["ss_mean_deg", "ss_max_deg", "jitter_p2p_deg", "t_at_torque_limit_s", "peak_h_pct", "effort_Nms",
        "effort_slew_Nms", "effort_hold_Nms"]


def summary(rows):
    settle = [r["settling_s"] for r in rows if r["settling_s"] is not None]
    s = {"n_runs": len(rows), "meets_requirement": sum(r["meets_req"] for r in rows),
         "meets_accuracy": sum(r["meets_accuracy"] for r in rows),
         "runs_settled": len(settle), "settling_s_median": st.median(settle) if settle else None,
         "runs_hit_momentum_saturation": sum(r["hit_momentum_sat"] for r in rows)}
    for k in KEYS:
        s[k] = {"mean": st.mean(r[k] for r in rows), "max": max(r[k] for r in rows)}
    if "handoff_s" in rows[0]:
        s["handoff_s"] = [r["handoff_s"] for r in rows]
        s["handoff_err_deg"] = [r["handoff_err_deg"] for r in rows]
    s["rows"] = [{k: r[k] for k in ("run", "meets_req", "settling_s", *KEYS)} for r in rows]
    return s


def collect():
    out = {}
    for name, suffix, label in SETS:
        rows = load(os.path.join("scratch", "runs_hybrid" + suffix, name))
        by = {c: [r for r in rows if r["controller"] == c] for c in ("lqr", "mppi", "hybrid")}
        by[STATE] = load(os.path.join("scratch", "runs_hybrid_state" + suffix, name))
        n = {c: len(v) for c, v in by.items()}
        assert len(set(n.values())) == 1, (name, suffix, n)
        out[name + suffix] = {"label": label, **{c: summary(v) for c, v in by.items()}}
    return out


def table(res):
    print("| scenario | controller | meets requirement | median settling, s (settled) | steady error, mean / worst, ° "
          "| worst jitter, ° | at torque limit, s | peak momentum, % | effort: first 30 s / last 30 s / total, mN m s |")
    print("|" + "---|" * 9)
    for r in res.values():
        for c in NAMES:
            s = r[c]
            m = "never" if s["settling_s_median"] is None else f"{s['settling_s_median']:.1f}"
            print(f"| {r['label']} | {NAMES[c]} | {s['meets_requirement']}/{s['n_runs']} | {m} "
                  f"({s['runs_settled']}/{s['n_runs']}) | {s['ss_mean_deg']['mean']:.2f} / {s['ss_max_deg']['max']:.2f} "
                  f"| {s['jitter_p2p_deg']['max']:.2f} | {s['t_at_torque_limit_s']['mean']:.1f} "
                  f"| {s['peak_h_pct']['max']:.0f} | {1e3 * s['effort_slew_Nms']['mean']:.0f} / "
                  f"{1e3 * s['effort_hold_Nms']['mean']:.0f} / {1e3 * s['effort_Nms']['mean']:.0f} |")


def chart(res, out):
    cs = ["lqr", "mppi", "hybrid"]
    style = {**STYLE, "hybrid": dict(color="#00b894", label="Hybrid (MPPI 30 s, then LQR)")}
    metrics = [("meets requirement\n(% of runs)", lambda s: 100 * s["meets_requirement"] / s["n_runs"]),
               ("effort in the first 30 s\n(mN m s, mean per run)", lambda s: 1e3 * s["effort_slew_Nms"]["mean"]),
               ("effort in the last 30 s, holding\n(mN m s, mean per run)", lambda s: 1e3 * s["effort_hold_Nms"]["mean"])]
    fig, axs = plt.subplots(1, 3, figsize=(8.6, 4.2), sharey=True, gridspec_kw={"wspace": 0.12})
    y = np.arange(len(res))
    top = max(metrics[1][1](r[c]) for r in res.values() for c in cs)
    for j, (ax, (title, f)) in enumerate(zip(axs, metrics)):
        for i, c in enumerate(cs):
            v = [f(r[c]) for r in res.values()]
            ax.barh(y + (i - 1) * 0.27, v, height=0.24, color=style[c]["color"], label=style[c]["label"])
            for yy, vv in zip(y + (i - 1) * 0.27, v):
                ax.text(vv, yy, f" {vv:.0f}", va="center", fontsize=7, color=INK)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 118 if j == 0 else top * 1.15)  # both effort panels share one scale
    axs[0].set_yticks(y, [r["label"] for r in res.values()])
    axs[0].invert_yaxis()
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.04))
    fig.savefig(out, bbox_inches="tight")


if __name__ == "__main__":
    res = collect()
    json.dump(res, open("results/hybrid.json", "w"), indent=1)
    table(res)
    chart(res, "results/chart_hybrid.png")
