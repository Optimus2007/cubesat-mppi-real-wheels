"""Run the filmed cases and keep each run's Elodin database and full-rate series.

    python video/record_runs.py <work folder> [--only slew_lqr,...] [--workers 2]

  slew   scenario (b), slew 01: 90 deg about -x from rest, physics at 1000 Hz
  stuck  scenario (c), slew 00: 90 deg about +x, wheels preloaded to 75 %, the example's cutoff
         order, physics at the example's 120 Hz (at 1000 Hz LQR does not get stuck, see README)

Writes <work>/<case>_<controller>.db, .npz and .json. The work folder must not be on exFAT: the
databases are 8 GB sparse files. Delete them when the video is done.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

SIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim")
sys.path.insert(0, SIM)
import run_all  # noqa: E402

CASES = {"slew": ("b", "01", 1000), "stuck": ("c", "00", 120)}
MIN_FREE_GB = 15


def record(work, case, ctrl):
    scenario, idx, rate = CASES[case]
    env = next(e for n, c, e in run_all.jobs(scenario) if n == f"{ctrl}_{idx}")
    base = os.path.join(work, f"{case}_{ctrl}")
    if shutil.disk_usage(work).free < MIN_FREE_GB * 1e9:
        raise SystemExit(f"less than {MIN_FREE_GB} GB free, not starting {case}_{ctrl}")
    shutil.rmtree(base + ".db", ignore_errors=True)
    e = {**os.environ, **env, "CUBESAT_RATE_HZ": str(rate), "CUBESAT_WHEEL_ANGLE": "1",
         "CUBESAT_SERIES": "full", "CUBESAT_DB": base + ".db", "TMPDIR": work,
         # the capture stops at exact times; a high speed only shortens the way between them
         "CUBESAT_PLAYBACK": "60",
         "PYTHONDONTWRITEBYTECODE": "1"}
    with open(base + ".json", "w") as f, open(base + ".err", "w") as g:
        subprocess.run([sys.executable, os.path.join(SIM, "run_one.py"), ctrl, str(run_all.SECONDS),
                        base + ".npz"], env=e, stdout=f, stderr=g, check=True)
    r = json.loads(open(base + ".json").read().strip().splitlines()[-1])
    return (f"{case}_{ctrl}: {rate} Hz, meets requirement {r['meets_req']}, settled {r['settling_s']} s, "
            f"worst error {r['ss_max_deg']:.2f} deg, jitter {r['jitter_p2p_deg']:.2f} deg, "
            f"{r['t_at_torque_limit_s']:.1f} s at the torque limit")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    todo = [(c, k) for c in CASES for k in ("lqr", "mppi")
            if not a.only or f"{c}_{k}" in a.only.split(",")]
    with ThreadPoolExecutor(a.workers) as ex:
        for line in ex.map(lambda t: record(a.work, *t), todo):
            print(line, flush=True)
