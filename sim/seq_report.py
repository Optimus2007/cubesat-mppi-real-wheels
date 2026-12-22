"""Summarise the back to back slew runs: results/back_to_back.json, the chart and the README table.

    python sim/seq_report.py [--runs scratch/runs_seq]
"""
import argparse
import glob
import json
import os
import statistics as st

import numpy as np

NAMES = {"lqr": "LQR", "mppi": "MPPI", "hybrid_time": "hybrid, 30 s", "hybrid_state": "hybrid, error + rate"}
VARIANTS = {
    "plain": "hybrid study model, no external torque",
    "dist": "as plain, plus an ASSUMED constant 1e-6 N m body-fixed disturbance torque",
    "gyro": "as plain, plus the wheels' gyroscopic torque that the example leaves out",
    "gyro_dist": "gyroscopic torque and the ASSUMED 1e-6 N m disturbance"}


def hmax(v):
    return max(abs(x) for x in v)


def summary(runs):
    sl = [s for r in runs for s in r["slews"]]
    met = [s["met_after_s"] for s in sl if s["met_after_s"] is not None]
    n = len(runs[0]["slews"])
    by = lambda f: [st.mean(f(r["slews"][k]) for r in runs) for k in range(n)]  # noqa: E731
    left = by(lambda s: hmax(s["end_h_pct"]))
    out = {"sequences": len(runs), "slews": len(sl), "passes": sum(s["passes"] for s in sl),
           "sequences_all_pass": sum(r["passes"] == n for r in runs),
           "passes_by_slew": [sum(r["slews"][k]["passes"] for r in runs) for k in range(n)],
           "met_after_s": {"n": len(met), "median": st.median(met) if met else None, "max": max(met, default=None)},
           "peak_h_pct": {"median": st.median(s["peak_h_pct"] for s in sl), "max": max(s["peak_h_pct"] for s in sl)},
           "mean_peak_h_pct_by_slew": by(lambda s: s["peak_h_pct"]),
           "mean_left_h_pct_by_slew": left,
           "mean_left_h_pct_before_first": st.mean(hmax(r["slews"][0]["start_h_pct"]) for r in runs),
           "sequences_hitting_99pct": sum(any(s["peak_h_pct"] >= 99 for s in r["slews"]) for r in runs),
           "cutoff_events": sum(s["cutoff_events"] for s in sl),
           "slews_with_cutoff": sum(s["cutoff_events"] > 0 for s in sl),
           "effort_mNms_per_slew": 1e3 * st.mean(s["effort_Nms"] for s in sl),
           "mean_sequence_s": st.mean(r["sim_s"] for r in runs),
           "max_est_err_deg": max(s["max_est_err_deg"] for s in sl)}
    if "handoffs" in sl[0]:
        t = [s["handoff_s"] for s in sl if s["handoff_s"] is not None]
        out["handoff"] = {"slews_with_handoff": len(t), "median_s": st.median(t) if t else None,
                          "min_s": min(t, default=None), "max_s": max(t, default=None),
                          "more_than_one_handoff": sum(s["handoffs"] > 1 for s in sl),
                          "back_to_mppi": sum(s["back_to_mppi"] for s in sl),
                          "trigger_lost_after_handoff": sum(s.get("trigger_lost", 0) for s in sl),
                          "slews_with_trigger_lost": sum(s.get("trigger_lost", 0) > 0 for s in sl)}
    return out


def collect(d):
    groups = {}
    for f in sorted(glob.glob(os.path.join(d, "[!.]*.json"))):
        v, mode, h, c, i = os.path.basename(f)[:-5].split("__")
        r = {"sequence": int(i), **json.load(open(f))}
        for k in ("ticks", "compile_s", "wall_s"):
            r.pop(k)
        groups.setdefault((v, mode, h, c), []).append(r)
    return groups


def show(groups):
    for (v, mode, h, c), runs in sorted(groups.items()):
        s = summary(runs)
        m = s["met_after_s"]
        print(f"{v:9s} {mode:5s} {h} {c:12s} n{s['sequences']:2d} pass {s['passes']:2d}/{s['slews']} "
              f"allpass {s['sequences_all_pass']:2d} met {m['n']:2d} med {m['median'] or 0:5.1f} max {m['max'] or 0:5.1f} "
              f"peak {s['peak_h_pct']['median']:3.0f}/{s['peak_h_pct']['max']:3.0f} left {s['mean_left_h_pct_before_first']:3.0f}>"
              + ",".join(f"{x:.0f}" for x in s["mean_left_h_pct_by_slew"])
              + f" cut {s['cutoff_events']}({s['slews_with_cutoff']}) sat {s['sequences_hitting_99pct']} "
                f"eff {s['effort_mNms_per_slew']:.0f} est {s['max_est_err_deg']:.1f} "
              + (str(list(s["handoff"].values())) if "handoff" in s else ""))


def rounded(x):
    if isinstance(x, float):
        return float(f"{x:.5g}")
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    return [rounded(v) for v in x] if isinstance(x, list) else x


def write_json(groups, out):
    from seq_defs import SEEDS, sequence
    res = {"setup": {
        "note": "simulation only; every controller gets the same axes and momentum signs",
        "cutoff_order": "clipfirst (torque clipped before the momentum cutoff test) for all controllers",
        "modes": {"b2b": "A: next slew once 2 deg and 0.3 deg per 10 s have held for 10 s, timeout 170 s",
                  "fixed": "B: every slew gets 170 s, judged on its last 30 s"},
        "variants": VARIANTS,
        "sequences": [{"seed": s, "axes": sequence(s)[0].tolist(), "h0_signs": sequence(s)[1].tolist()} for s in SEEDS]}}
    res["results"] = [{"variant": v, "mode": m, "start_h_pct": int(h[1:]), "controller": c, "summary": summary(rs),
                       "sequences": [{"sequence": r["sequence"], "sim_s": r["sim_s"],
                                      "slews": [{k: x for k, x in s.items() if k != "axis"} for s in r["slews"]]}
                                     for r in rs]} for (v, m, h, c), rs in sorted(groups.items())]
    with open(out, "w") as f:
        json.dump(rounded(res), f, separators=(",", ":"))


def tables(groups):
    lab = {"plain": "hybrid study model", "dist": "+ disturbance*", "gyro": "+ gyroscopic torque",
           "gyro_dist": "+ gyroscopic torque and disturbance*"}
    print("| model | controller | A, 0 % | A, 50 % | B, 0 % | B, 50 % | momentum left after slew 1 → 8, % (B, 0 %) "
          "| highest peak, % (B, 0 %) |\n" + "|---" * 8 + "|")
    for v in VARIANTS:
        for c in NAMES:
            S = {(m, h): summary(groups[v, m, h, c]) for m in ("b2b", "fixed") for h in ("h00", "h50")}
            f = S["fixed", "h00"]
            left = f["mean_left_h_pct_by_slew"]
            print(f"| {lab[v]} | {NAMES[c]} | " + " | ".join(f"{x['passes']}/{x['slews']}" for x in S.values())
                  + f" | {left[0]:.0f} → {left[-1]:.0f} | {f['peak_h_pct']['max']:.0f} |")


def chart(d, out, seq=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from charts import INK, INK2, LQR_C, MPPI_C
    color = dict(zip(NAMES, (LQR_C, MPPI_C, "#00b894", "#8b5cf6")))
    cols = [("plain", "Hybrid study model\n(no gyroscopic torque)"), ("gyro", "Gyroscopic torque added")]
    fig, axs = plt.subplots(4, 2, figsize=(8.6, 6.4), sharex=True, sharey=True, gridspec_kw={"hspace": 0.18, "wspace": 0.06})
    for j, (v, title) in enumerate(cols):
        axs[0, j].set_title(title, fontsize=9, color=INK, loc="left")
        for i, c in enumerate(NAMES):
            ax, z = axs[i, j], np.load(os.path.join(d, f"{v}__fixed__h00__{c}__{seq:02d}.npz"))
            ax.plot(z["t"] / 60, np.abs(z["h"]).max(1) / 10.8e-3 * 100, color=color[c], lw=1.4)
            ax.axhline(100, color=INK2, lw=0.8, ls=":")
            for k in range(8):
                ax.axvline((10 + 170 * k) / 60, color="#d9d9d9", lw=0.6, zorder=0)
            ax.grid(axis="x", visible=False)
            ax.set_ylim(0, 112)
            ax.set_yticks([0, 50, 100])
        axs[3, j].set_xlabel("time (min); thin lines mark the 8 slew commands")
    for i, c in enumerate(NAMES):
        axs[i, 0].set_ylabel({"hybrid_time": "Hybrid\n30 s", "hybrid_state": "Hybrid\nerror + rate"}.get(c, NAMES[c]),
                             rotation=0, ha="right", va="center", labelpad=8)
    fig.suptitle("Fullest wheel, % of momentum capacity (dotted line = 100 %)\n"
                 "8 slews of 90°, 170 s each, wheels start at 0 %, no external torque, first of 10 sequences",
                 fontsize=9.5, color=INK, x=0.02, ha="left", y=1.0)
    fig.savefig(out, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="scratch/runs_seq")
    a = ap.parse_args()
    g = collect(a.runs)
    assert len(g) == 64 and all(len(r) == 10 for r in g.values()), "runs missing"
    show(g)
    write_json(g, "results/back_to_back.json")
    tables(g)
    chart(a.runs, "results/chart_back_to_back.png")
