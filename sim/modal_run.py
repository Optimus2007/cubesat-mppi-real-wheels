"""Run the same sets as run_all.py on Modal CPU containers instead of this machine.

    modal run sim/modal_run.py --sets c_cf,b_cf,a_cf [--names lqr_00,mppi_00] [--out scratch/runs]
        [--only hybrid,lqr]   # controllers
        [--env HYBRID_RULE=err,HYBRID_ERR_DEG=5]   # extra settings for every run
        [--rate 1000]   # sim rate in Hz; use a separate --out for it

Writes the same <out>/<set>/<name>.json and .npz files; finished runs are skipped.
"""
import os
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
app = modal.App("cubesat-mppi-real-wheels")
image = modal.Image.debian_slim(python_version="3.13").pip_install(
    "elodin==0.23.0", "jax==0.10.0", "jaxlib==0.10.0", "numpy==2.5.5", "polars==2.2.0")
if modal.is_local():
    image = image.add_local_dir(HERE, "/root/sim", ignore=["**/._*", "**/__pycache__/**"])


@app.function(image=image, cpu=2.0, memory=4096, timeout=3600, max_containers=20)
def one(set_name, name, ctrl, env, seconds):
    import subprocess
    import tempfile
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        npz = os.path.join(tmp, "out.npz")
        p = subprocess.run([sys.executable, "/root/sim/run_one.py", ctrl, str(seconds), npz],
                           env={**os.environ, **env, "TMPDIR": tmp}, capture_output=True, text=True)
        data = open(npz, "rb").read() if os.path.exists(npz) else b""
    return set_name, name, p.returncode, p.stdout, p.stderr, data, time.time() - t0


@app.local_entrypoint()
def main(sets: str, names: str = "", out: str = "scratch/runs", rate: int = 120, only: str = "", env: str = ""):
    import json
    sys.path.insert(0, HERE)
    import run_all
    extra = dict(kv.split("=", 1) for kv in env.split(",") if kv)
    todo = []
    for s in sets.split(","):
        os.makedirs(os.path.join(out, s), exist_ok=True)
        for name, ctrl, job_env in run_all.jobs(s):
            f = os.path.join(out, s, name + ".json")
            if only and ctrl not in only.split(","):
                continue
            if (names and name not in names.split(",")) or (os.path.exists(f) and os.path.getsize(f)):
                continue
            todo.append((s, name, ctrl, {**job_env, **extra, "CUBESAT_RATE_HZ": str(rate)}, run_all.SECONDS))
    print(len(todo), "runs", flush=True)
    secs = failed = 0
    for r in one.starmap(todo, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            failed += 1
            print("FAILED", repr(r)[:300], flush=True)
            continue
        s, name, code, so, se, data, dt = r
        secs += dt
        base = os.path.join(out, s, name)
        if code or not data or not so.strip():
            failed += 1
            print("FAILED", s, name, code, se[-800:], flush=True)
            continue
        open(base + ".npz", "wb").write(data)
        open(base + ".json", "w").write(so)
        m = json.loads(so.strip().splitlines()[-1])
        print(s, name, "ok" if m["meets_req"] else "--", f"ss_max {m['ss_max_deg']:.2f}",
              f"peak_h {m['peak_h_pct']:.0f}% {dt:.0f}s", flush=True)
    print(f"MODAL_DONE runs={len(todo)} failed={failed} container_seconds={secs:.0f}")
