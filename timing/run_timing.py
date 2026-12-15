"""Run every MPPI timing benchmark and write results/timing.json. Run it with nothing else busy.

    python timing/run_timing.py [--container]

Mac: JAX jit (single thread), NumPy, Rust (cargo build --release, single thread).
--container: the same three inside an aarch64 Linux container (timing/run_arm_container.sh).
The budget each number is compared with comes from the example: one control tick at 120 Hz
(main.py line 44) is 8.333 ms, and MPPI plans every 12th tick (100 ms).
"""
import json
import os
import platform
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
N = 300


def sh(cmd, **kw):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True, **kw).stdout


def lines(out):
    return [json.loads(x) for x in out.splitlines() if x.startswith("{")]


def mac_info():
    def sysctl(k):
        try:
            return sh(["sysctl", "-n", k]).strip()
        except Exception:  # noqa: BLE001
            return None
    return {"cpu": sysctl("machdep.cpu.brand_string"), "os": platform.platform(), "python": platform.python_version()}


def main():
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    res = {"budget": {"control_tick_us": 1e6 / 120, "plan_period_us": 1e6 / 10,
                      "source": "elodin examples/cube-sat/main.py l.44 SIM_TIME_STEP = 1/120; MPPI plans every 12 ticks"},
           "where": {"mac": mac_info()}, "runs": []}
    for impl, n in (("jax", N), ("numpy", 20)):
        for r in lines(sh([PY, "timing/bench_mppi.py", impl, str(n)], env=env)):
            r["measured_on"] = "Apple M2 MacBook Air, macOS, single thread"
            res["runs"].append(r)
    tgt = os.path.join(ROOT, "target")
    sh(["cargo", "build", "--release", "-q", "--manifest-path", "timing/mppi_rs/Cargo.toml", "--target-dir", tgt],
       env={**env, "PATH": os.path.expanduser("~/.cargo/bin") + ":" + env["PATH"]})
    prm = os.path.join(tgt, "mppi_params.txt")
    sh([PY, "timing/bench_mppi.py", "params", prm], env=env)
    for r in lines(sh([os.path.join(tgt, "release", "mppi_rs"), "bench", prm, str(N)])):
        r["measured_on"] = "Apple M2 MacBook Air, macOS, single thread"
        res["runs"].append(r)
    check = lines(sh([PY, "timing/bench_mppi.py", "check", os.path.join(tgt, "release", "mppi_rs")], env=env))
    res["equivalence_check"] = check[0] if check else None
    if "--container" in sys.argv:
        for r in lines(sh(["bash", "timing/run_arm_container.sh", str(N)], env=env)):
            r["measured_on"] = "aarch64 Linux container (Colima VM) on the same Apple M2, single thread"
            res["runs"].append(r)
    for r in res["runs"]:
        r["plan_pct_of_control_tick"] = 100 * r["plan_us_median"] / res["budget"]["control_tick_us"]
        r["amortised_us_per_tick"] = r["plan_us_median"] / 12
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "results", "timing.json"), "w"), indent=1)
    for r in res["runs"]:
        print(f"{r['impl']:6s} {r['measured_on'][:40]:40s} median {r['plan_us_median']:9.1f} us  p99 {r['plan_us_p99']:9.1f} us"
              f"  ({r['plan_pct_of_control_tick']:.0f}% of 8.33 ms tick)")
    print("check", res["equivalence_check"])


if __name__ == "__main__":
    main()
