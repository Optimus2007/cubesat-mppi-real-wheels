"""Run a named set of cube-sat runs in parallel.

    python sim/run_all.py <set> [--workers 6] [--out scratch/runs] [--env K=V ...]

Sets (attitudes are the 20 evaluation attitudes of the earlier example run, eval_q0 below;
MPPI was tuned only on TUNE_Q0 and TUNE_SLEW, never on these):
  tune     real wheels: 3 tuning attitudes from rest + 1 tuning slew with 50 % preload
  a_ex     example wheels + example inertia, 20 attitudes, 80 deg/s initial spin (as shipped)
  a        real wheels, 20 attitudes, from rest
  a80      real wheels, first 5 attitudes, the example's 80 deg/s initial spin
  b        real wheels, 8 slews of 90 deg from the pointing goal at rest (slew at t = 10 s)
  c        as b, with every wheel preloaded to 75 % of its momentum capacity (8 sign patterns)
  a_cf, b_cf, c_cf   a, b, c with CUBESAT_CUTOFF=clipfirst
  htune    the tune set for every hybrid handoff rule in HYBRID_CONFIGS (hybrid only)
Each run writes <out>/<set>/<name>.json (one metrics line) and .npz (10 Hz series).
"""
import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

EVAL_Q0 = ["0.186517,-0.195973,0.950047,0.155616", "-0.308495,0.208245,0.750981,0.545429",
           "-0.446269,-0.802458,-0.395245,0.026207", "0.846606,0.079668,0.453669,0.266638",
           "-0.423380,-0.246050,0.320208,0.810972", "-0.082121,0.873039,-0.424996,0.224581",
           "-0.605352,-0.062991,0.498167,0.617584", "0.398236,-0.191577,0.878400,0.181989",
           "-0.227410,0.772451,0.306582,0.507554", "-0.360509,-0.071467,0.432269,0.823450",
           "-0.501662,0.603208,0.536250,0.311306", "0.106752,-0.126721,0.588557,0.791294",
           "-0.703252,-0.513339,-0.139500,0.471656", "-0.002971,0.437944,-0.859485,0.263592",
           "-0.271368,-0.439404,0.747521,0.417726", "0.198580,0.532265,-0.791420,0.225642",
           "0.156372,-0.122910,0.752686,0.627619", "0.264662,-0.920793,0.021742,0.285696",
           "-0.395217,0.243244,-0.717249,0.519798", "-0.286703,0.405246,0.021260,0.867828"]
TUNE_Q0 = ["-0.341102,0.221254,0.913613,0.002776", "-0.121066,-0.182980,0.632985,0.742423",
           "0.494481,-0.071517,-0.582231,0.641390"]
SLEW_AXES = ["1,0,0", "-1,0,0", "0,1,0", "0,-1,0", "0,0,1", "0,0,-1", "1,1,1", "1,-1,0"]
SECONDS = 180.0
CONTROLLERS = ("lqr", "mppi", "hybrid")
# handoff rules tried for the hybrid, on the tuning set only
HYBRID_CONFIGS = {
    **{f"err{e}": {"HYBRID_RULE": "err", "HYBRID_ERR_DEG": str(e)} for e in (2, 5, 10, 20, 40)},
    **{f"err{e}rate{r}": {"HYBRID_RULE": "errrate", "HYBRID_ERR_DEG": str(e), "HYBRID_RATE_DEG_S": str(r)}
       for e, r in ((5, 0.5), (5, 1), (10, 1), (10, 2), (20, 2))},
    **{f"time{s}": {"HYBRID_RULE": "time", "HYBRID_TIME_S": str(s)} for s in (10, 15, 20, 25, 30)},
}


def jobs(name):
    if name.endswith("_cf"):  # same runs with the clip-first wheel model
        return [(n, c, {**e, "CUBESAT_CUTOFF": "clipfirst"}) for n, c, e in jobs(name[:-3])]
    if name == "htune":
        return [(f"{cfg}__{n}", c, {**e, **h}) for cfg, h in HYBRID_CONFIGS.items()
                for n, c, e in jobs("tune") if c == "hybrid"]
    import params as P  # noqa: F401  (CONFIG comes from each job's env)
    h75 = 0.75 * 10.8e-3  # CubeWheel Medium capacity, params.CW_MED_H_MAX
    out = []
    for ctrl in CONTROLLERS:
        if name == "tune":
            for i, q in enumerate(TUNE_Q0):
                out.append((f"{ctrl}_att{i}", ctrl, {"CUBESAT_Q0": q, "CUBESAT_W0_DEG": "0"}))
            out.append((f"{ctrl}_slew", ctrl, {"CUBESAT_Q0": "goal", "CUBESAT_W0_DEG": "0",
                                               "CUBESAT_SLEW_T": "10", "CUBESAT_SLEW_DEG": "60",
                                               "CUBESAT_SLEW_AXIS": "0,1,1",
                                               "CUBESAT_H0": f"{0.5*10.8e-3},{-0.5*10.8e-3},{0.5*10.8e-3}"}))
        elif name in ("a", "a_ex", "a80"):
            qs = EVAL_Q0[:5] if name == "a80" else EVAL_Q0
            w0 = "0" if name == "a" else "80"
            env = {"CUBESAT_CONFIG": "example"} if name == "a_ex" else {}
            for i, q in enumerate(qs):
                out.append((f"{ctrl}_{i:02d}", ctrl, {**env, "CUBESAT_Q0": q, "CUBESAT_W0_DEG": w0}))
        elif name in ("b", "c"):
            signs = list(itertools.product((1, -1), repeat=3))
            for i, ax in enumerate(SLEW_AXES):
                env = {"CUBESAT_Q0": "goal", "CUBESAT_W0_DEG": "0", "CUBESAT_SLEW_T": "10",
                       "CUBESAT_SLEW_DEG": "90", "CUBESAT_SLEW_AXIS": ax}
                if name == "c":
                    env["CUBESAT_H0"] = ",".join(f"{s*h75:.6e}" for s in signs[i])
                out.append((f"{ctrl}_{i:02d}", ctrl, env))
        else:
            raise SystemExit(f"unknown set {name}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="scratch/runs")
    ap.add_argument("--tag", default="")
    ap.add_argument("--only", default="", help="lqr, mppi or hybrid")
    ap.add_argument("--env", nargs="*", default=[])
    a = ap.parse_args()
    extra = dict(kv.split("=", 1) for kv in a.env)
    d = os.path.join(a.out, a.set + a.tag)
    os.makedirs(d, exist_ok=True)

    def run(job):
        name, ctrl, env = job
        if a.only and ctrl != a.only:
            return None
        base = os.path.join(d, name)
        if os.path.exists(base + ".json") and os.path.getsize(base + ".json") > 0:
            return base
        # elodin leaves its database in TMPDIR: 8 GB sparse files, ~35 MB really used. Keep it on
        # the system disk: exFAT has no sparse files, so there each run would take 64 GB.
        tmp = tempfile.mkdtemp(prefix="cubesat_run_")
        e = {**os.environ, **env, **extra, "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": tmp}
        with open(base + ".json", "w") as f, open(base + ".err", "w") as g:
            try:
                subprocess.run([sys.executable, os.path.join(HERE, "run_one.py"), ctrl, str(SECONDS),
                                base + ".npz"], env=e, stdout=f, stderr=g, check=False)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        return base

    with ThreadPoolExecutor(a.workers) as ex:
        for b in ex.map(run, jobs(a.set)):
            if b:
                try:
                    r = json.loads(open(b + ".json").read().strip().splitlines()[-1])
                    print(os.path.basename(b), "ok" if r["meets_req"] else "--",
                          f"ss_max {r['ss_max_deg']:.2f} peak_h {r['peak_h_pct']:.0f}%", flush=True)
                except Exception as err:  # noqa: BLE001
                    print(os.path.basename(b), "FAILED", err, flush=True)


if __name__ == "__main__":
    main()
