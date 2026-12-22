"""Back to back slew sequences on Modal CPU containers (runs sim/run_seq.py).

    modal run sim/modal_seq.py --cap 5 [--variants plain,dist] [--names plain__fixed__h50__mppi__00] [--out scratch/runs_seq]

10 sequences x 8 slews x 4 controllers x 2 modes x 2 starting momenta per variant. Every controller gets
the same axes and momentum signs (seeds in SEEDS). Finished runs are skipped. Stops the app
before finished plus in-flight work could cost more than --cap dollars.
"""
import os
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
app = modal.App("cubesat-back-to-back")
image = modal.Image.debian_slim(python_version="3.13").pip_install(
    "elodin==0.23.0", "jax==0.10.0", "jaxlib==0.10.0", "numpy==2.5.5", "polars==2.2.0")
if modal.is_local():
    image = image.add_local_dir(HERE, "/root/sim", ignore=["**/._*", "**/__pycache__/**"])

CORES, GIB = 2.0, 4
USD_PER_S = CORES * 0.0000131 + GIB * 0.00000222  # Modal function list price, per physical core and GiB
MAX_CONTAINERS = 50
IN_FLIGHT_USD = MAX_CONTAINERS * 450 * USD_PER_S  # worst case unfinished work; the longest run takes about 430 s
SEEDS = list(range(1000, 1010))
N_SLEWS = 8
CONTROLLERS = {
    "lqr": ("lqr", {}), "mppi": ("mppi", {}),
    "hybrid_time": ("hybrid", {"HYBRID_RULE": "time", "HYBRID_TIME_S": "30"}),
    "hybrid_state": ("hybrid", {"HYBRID_RULE": "errrate", "HYBRID_ERR_DEG": "5", "HYBRID_RATE_DEG_S": "0.5"}),
}
_D = 1e-6 / 3 ** 0.5  # ASSUMPTION: 1e-6 N m constant torque, fixed in the body, along (1,1,1); see sources.md
VARIANTS = {"plain": {}, "dist": {"CUBESAT_DIST_NM": f"{_D},{_D},{_D}"}}
VARIANTS["gyro"] = {"CUBESAT_GYRO": "1"}
VARIANTS["gyro_dist"] = {**VARIANTS["gyro"], **VARIANTS["dist"]}


def sequence(seed):
    """Slew axes (uniform on the sphere) and wheel momentum signs of one sequence."""
    import numpy as np
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(N_SLEWS, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return a, rng.choice([-1.0, 1.0], size=3)


def jobs(variants):
    out = []
    for i, seed in enumerate(SEEDS):
        axes, signs = sequence(seed)
        for v in variants:
            for mode in ("b2b", "fixed"):
                for h in (0, 50):
                    for c, (ctrl, env) in CONTROLLERS.items():
                        out.append((f"{v}__{mode}__h{h:02d}__{c}__{i:02d}", ctrl, {
                            **VARIANTS[v], **env, "CUBESAT_CUTOFF": "clipfirst", "CUBESAT_SEQ_MODE": mode,
                            "CUBESAT_SEQ_WINDOW_S": "170",
                            "CUBESAT_SEQ_AXES": ";".join(",".join(f"{x:.9f}" for x in a) for a in axes),
                            "CUBESAT_H0": ",".join(f"{s * h / 100 * 10.8e-3:.9e}" for s in signs)}))
    return out


@app.function(image=image, cpu=CORES, memory=GIB * 1024, timeout=1200, max_containers=MAX_CONTAINERS)
def one(name, ctrl, env):
    import resource
    import subprocess
    import tempfile
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        npz = os.path.join(tmp, "out.npz")
        p = subprocess.run([sys.executable, "/root/sim/run_seq.py", ctrl, npz],
                           env={**os.environ, **env, "TMPDIR": tmp}, capture_output=True, text=True)
        data = open(npz, "rb").read() if os.path.exists(npz) else b""
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
    return name, p.returncode, p.stdout, p.stderr, data, time.time() - t0, rss


@app.local_entrypoint()
def main(cap: float, variants: str = "plain,dist", names: str = "", out: str = "scratch/runs_seq"):
    import json
    os.makedirs(out, exist_ok=True)
    todo = [j for j in jobs(variants.split(",")) if (not names or j[0] in names.split(","))
            and not os.path.exists(os.path.join(out, j[0] + ".json"))]
    print(len(todo), "runs", flush=True)
    secs = failed = done = 0
    for r in one.starmap(todo, order_outputs=False, return_exceptions=True):
        done += 1
        if isinstance(r, Exception):
            failed += 1
            print("FAILED", repr(r)[:300], flush=True)
            continue
        name, code, so, se, data, dt, rss = r
        secs += dt
        if code or not data or not so.strip():
            failed += 1
            print("FAILED", name, code, se[-800:], flush=True)
        else:
            line = so.strip().splitlines()[-1]
            m = json.loads(line)
            open(os.path.join(out, name + ".npz"), "wb").write(data)
            open(os.path.join(out, name + ".json"), "w").write(line + "\n")
            print(f"{name} {m['passes']}/{m['n_slews']} sim {m['sim_s']:.0f}s took {dt:.0f}s rss {rss:.1f}GB "
                  f"spent ~${secs * USD_PER_S:.2f}", flush=True)
        if done < len(todo) and secs * USD_PER_S > cap - IN_FLIGHT_USD:
            print("STOPPED: estimated spend near the cap", flush=True)
            raise SystemExit(1)
    print(f"MODAL_DONE runs={done} failed={failed} container_seconds={secs:.0f} est_usd={secs * USD_PER_S:.3f}")
