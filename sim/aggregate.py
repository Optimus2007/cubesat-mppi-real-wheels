"""Summarise runs into small JSON files under results/.

    python sim/aggregate.py tune  [--runs scratch/runs]   -> results/mppi_tuning.json
    python sim/aggregate.py eval  [--runs scratch/runs]   -> results/summary.json
"""
import argparse
import glob
import json
import os
import statistics as st


def load(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        try:
            r = json.loads(open(f).read().strip().splitlines()[-1])
        except Exception:  # noqa: BLE001
            continue
        r["run"] = os.path.basename(f)[:-5]
        rows.append(r)
    return rows


def summ(rows):
    if not rows:
        return None
    settle = [r["settling_s"] for r in rows if r["settling_s"] is not None]

    def s(k):
        v = [r[k] for r in rows]
        return {"mean": st.mean(v), "median": st.median(v), "max": max(v), "min": min(v)}

    return {
        "n_runs": len(rows),
        "meets_requirement": sum(r["meets_req"] for r in rows),
        "meets_accuracy_2deg": sum(r["meets_accuracy"] for r in rows),
        "settling_s": ({"median": st.median(settle), "mean": st.mean(settle), "max": max(settle)}
                       if settle else None),
        "never_settled": sum(r["settling_s"] is None for r in rows),
        "ss_mean_deg": s("ss_mean_deg"), "ss_max_deg": s("ss_max_deg"),
        "jitter_p2p_deg": s("jitter_p2p_deg"),
        "t_at_torque_limit_s": s("t_at_torque_limit_s"),
        "peak_h_pct": s("peak_h_pct"),
        "runs_hit_momentum_saturation": sum(r["hit_momentum_sat"] for r in rows),
        "effort_Nms": s("effort_Nms"),
        "wall_ms_per_tick": s("wall_ms_per_tick"),
    }


def tune(runs):
    out = []
    for d in sorted(glob.glob(os.path.join(runs, "tune_*"))):
        rows = [r for r in load(d) if r["controller"] == "mppi"]
        if len(rows) < 4:
            continue
        out.append({"config": os.path.basename(d)[5:], "n_meet": sum(r["meets_req"] for r in rows),
                    "mean_ss_max_deg": st.mean(r["ss_max_deg"] for r in rows),
                    "mean_ss_mean_deg": st.mean(r["ss_mean_deg"] for r in rows),
                    "max_peak_h_pct": max(r["peak_h_pct"] for r in rows),
                    "mean_effort_Nms": st.mean(r["effort_Nms"] for r in rows)})
    out.sort(key=lambda x: (-x["n_meet"], x["mean_ss_max_deg"]))
    lqr = summ([r for r in load(os.path.join(runs, "tune")) if r["controller"] == "lqr"])
    res = {"rule": "most tuning runs meeting the requirement, then lowest mean ss_max; "
                   "tuning set = 3 tuning attitudes from rest + 1 60 deg slew with 50 % preload",
           "chosen": out[0]["config"] if out else None, "configs": out, "lqr_on_tuning_set": lqr}
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/mppi_tuning.json", "w"), indent=1)
    for o in out[:10]:
        print(o)
    print("chosen", res["chosen"])


def tune_hybrid(runs, out):
    rows = load(os.path.join(runs, "htune"))
    cfg = {}
    for r in rows:
        cfg.setdefault(r["run"].split("__")[0], []).append(r)

    def line(name, rs):
        m = lambda k: st.mean(r[k] for r in rs)  # noqa: E731
        settle = [r["settling_s"] for r in rs]
        return {"config": name, "n_runs": len(rs), "n_meet": sum(r["meets_req"] for r in rs),
                "mean_effort_Nms": m("effort_Nms"), "mean_effort_slew_Nms": m("effort_slew_Nms"),
                "mean_effort_hold_Nms": m("effort_hold_Nms"),
                "mean_settling_s": None if None in settle else st.mean(settle),
                "max_jitter_p2p_deg": max(r["jitter_p2p_deg"] for r in rs),
                "mean_ss_mean_deg": m("ss_mean_deg"), "max_peak_h_pct": max(r["peak_h_pct"] for r in rs),
                "handoff_s": [r.get("handoff_s") for r in rs]}

    res = [line(k, v) for k, v in cfg.items()]
    res.sort(key=lambda x: (-x["n_meet"], x["mean_effort_Nms"]))
    base = load(os.path.join(runs, "tune"))
    ref = [line(c, [r for r in base if r["controller"] == c]) for c in ("lqr", "mppi")]
    json.dump({"rule": "most tuning runs meeting the requirement, then lowest mean total effort; tuning set = "
                       "3 tuning attitudes from rest + 1 60 deg slew with 50 % preload",
               "chosen": res[0]["config"], "configs": res, "reference": ref}, open(out, "w"), indent=1)
    for o in res + ref:
        print(f"{o['config']:12s} meet {o['n_meet']}/{o['n_runs']} effort {o['mean_effort_Nms']:.4f} slew "
              f"{o['mean_effort_slew_Nms']:.4f} hold {o['mean_effort_hold_Nms']:.4f} settle {o['mean_settling_s']} "
              f"jit max {o['max_jitter_p2p_deg']:.2f} handoff {[h and round(h, 1) for h in o['handoff_s']]}")


def evaluate(runs, out):
    sets = {"a_ex": "example wheels + OreSat inertia, 20 attitudes, 80 deg/s spin (as shipped)",
            "a": "real wheels, 20 attitudes from rest",
            "a80": "real wheels, 5 attitudes, example's 80 deg/s spin",
            "b": "real wheels, 8 x 90 deg slews then hold",
            "c": "real wheels, 8 x 90 deg slews, wheels preloaded to 75 % capacity",
            "a_cf": "as a, torque clipped before the momentum cutoff test",
            "b_cf": "as b, torque clipped before the momentum cutoff test",
            "c_cf": "as c, torque clipped before the momentum cutoff test"}
    res = {}
    for k, desc in sets.items():
        rows = load(os.path.join(runs, k))
        if not rows:
            continue
        by = {c: [r for r in rows if r["controller"] == c] for c in ("lqr", "mppi")}
        pairs = [(l, m) for l in by["lqr"] for m in by["mppi"] if l["run"][4:] == m["run"][5:]]
        res[k] = {"description": desc, "lqr": summ(by["lqr"]), "mppi": summ(by["mppi"]),
                  "paired_n": len(pairs),
                  "mppi_lower_ss_mean_in": sum(m["ss_mean_deg"] < l["ss_mean_deg"] for l, m in pairs),
                  "mppi_lower_ss_max_in": sum(m["ss_max_deg"] < l["ss_max_deg"] for l, m in pairs),
                  "mppi_faster_settle_in": sum((m["settling_s"] if m["settling_s"] is not None else 1e9)
                                               < (l["settling_s"] if l["settling_s"] is not None else 1e9)
                                               for l, m in pairs),
                  "mppi_lower_effort_in": sum(m["effort_Nms"] < l["effort_Nms"] for l, m in pairs),
                  "rows": [{kk: r[kk] for kk in ("run", "settling_s", "ss_mean_deg", "ss_max_deg",
                                                  "jitter_p2p_deg", "meets_req", "t_at_torque_limit_s",
                                                  "peak_h_pct", "effort_Nms")} for r in rows]}
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    for k, v in res.items():
        for c in ("lqr", "mppi"):
            s = v[c]
            if s:
                print(k, c, f"meet {s['meets_requirement']}/{s['n_runs']}", f"ss_max mean {s['ss_max_deg']['mean']:.3f}",
                      f"settle {s['settling_s']}", f"lim {s['t_at_torque_limit_s']['mean']:.1f}s",
                      f"peak_h {s['peak_h_pct']['max']:.0f}% sat {s['runs_hit_momentum_saturation']}",
                      f"effort {s['effort_Nms']['mean']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tune", "tune_hybrid", "eval"])
    ap.add_argument("--runs", default="scratch/runs")
    ap.add_argument("--out", default="results/summary.json", help="eval and tune_hybrid")
    a = ap.parse_args()
    if a.what == "tune":
        tune(a.runs)
    elif a.what == "tune_hybrid":
        tune_hybrid(a.runs, a.out)
    else:
        evaluate(a.runs, a.out)
