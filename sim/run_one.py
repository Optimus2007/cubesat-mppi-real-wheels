"""One cube-sat run, headless. Configure with environment variables (see make_sim.py), then

    python sim/run_one.py <lqr|mppi|hybrid> <seconds> [series_out.npz]

prints one JSON line of metrics. All pointing metrics use the TRUE attitude
(ore_sat.world_pos) against the goal (ore_sat.goal), not the Kalman estimate.

  err            pointing error angle, deg = 2 acos|w| of q_true^-1 * goal
  settling_s     first time after which err stays <= 2 deg (MinXSS accuracy) to the end
                 (measured from the slew command in slew runs); null if never
  ss_mean/max    mean / max err over the last 30 s
  jitter_p2p     largest peak-to-peak change of any body axis error component within a 10 s
                 window, over the last 30 s (MinXSS: <= 0.3 deg per 10 s; we apply it to all axes)
  meets_req      ss_max <= 2 deg and jitter_p2p <= 0.3 deg
  t_at_torque_limit_s  time any wheel's applied torque is at the clip (>= 99.9 % of TAU_MAX)
  peak_h_pct     max over wheels and time of |h| / H_MAX, percent
  hit_momentum_sat     peak_h_pct >= 99 %
  effort_Nms     sum over wheels of integral |applied torque| dt
  effort_slew_Nms / effort_hold_Nms    the same over the first 30 s after the slew command (or the
                 start) / over the last 30 s
  handoff_s, handoff_err_deg           hybrid only: when it switched to LQR after the slew command,
                 and the true error then; null if it never did
"""
import json
import os
import sys
import time

import numpy as onp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ctrl, seconds = sys.argv[1], float(sys.argv[2])
os.environ["CUBESAT_CONTROLLER"] = ctrl
import cubesat_sim as S  # noqa: E402
import params as P  # noqa: E402

SS_WINDOW = 30.0
dt = S.SIM_TIME_STEP
ticks = int(round(seconds / dt))
ex = S.w.build(S.system, simulation_rate=1.0 / dt, start_timestamp=S.START_TIMESTAMP_US,
               backend="jax-cpu", optimize=True,
               # $CUBESAT_DB keeps the run's database there (8 GB sparse files: never on exFAT)
               db_path=os.environ.get("CUBESAT_DB") or None,
               # playback speed the editor starts with when it opens that database
               default_playback_speed=float(os.environ.get("CUBESAT_PLAYBACK", "1")))
ex.run(1)  # first tick compiles; not timed
t0 = time.perf_counter()
ex.run(ticks)
wall = time.perf_counter() - t0
rw = [f"rw_{i}" for i in (1, 2, 3)]
cols = (["ore_sat.world_pos", "ore_sat.goal"] + [f"{r}.rw_force" for r in rw]
        + [f"{r}.rw_ang_momentum" for r in rw])
if ctrl == "hybrid":
    cols.append("ore_sat.hybrid_state")
df = ex.history(cols)
pos = onp.stack(df["ore_sat.world_pos"].to_numpy())
goal = onp.stack(df["ore_sat.goal"].to_numpy())
q = pos[:, :4] / onp.linalg.norm(pos[:, :4], axis=1, keepdims=True)
goal = goal / onp.linalg.norm(goal, axis=1, keepdims=True)


def qmul(a, b):
    ax, ay, az, aw = a.T
    bx, by, bz, bw = b.T
    return onp.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                      aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], 1)


e = qmul(q * onp.array([-1, -1, -1, 1.0]), goal)  # body frame error rotation
e = e * onp.sign(e[:, 3:4] + 1e-300)
err = onp.degrees(2 * onp.arccos(onp.clip(e[:, 3], 0, 1)))
evec = onp.degrees(2 * e[:, :3])  # small angle error per body axis, deg
n = len(err)
t = onp.arange(n) * dt
tau = onp.stack([onp.stack(df[f"{r}.rw_force"].to_numpy())[:, :3] for r in rw], 1)  # (n, 3 wheels, 3)
tau_axis = onp.stack([tau[:, i, i] for i in range(3)], 1)
h = onp.stack([onp.stack(df[f"{r}.rw_ang_momentum"].to_numpy())[:, i] for i, r in enumerate(rw)], 1)

t_cmd = S.SLEW_T if S.SLEW_T >= 0 else 0.0
above = onp.nonzero((err > P.REQ_ACCURACY_DEG) & (t >= t_cmd))[0]
if len(above) == 0:
    settle = 0.0
elif above[-1] == n - 1:
    settle = None
else:
    settle = float(t[above[-1] + 1] - t_cmd)
ss = t >= t[-1] - SS_WINDOW
win = int(round(P.REQ_JITTER_WINDOW_S / dt))
ev = evec[ss]
jit = max(float((ev[i:i + win].max(0) - ev[i:i + win].min(0)).max())
          for i in range(0, max(1, len(ev) - win + 1), S.PLAN_TICKS))
at_lim = onp.any(onp.abs(tau_axis[1:]) >= 0.999 * P.TAU_MAX, axis=1)
peak_h = float(onp.abs(h).max() / P.H_MAX * 100)
slew = (t >= t_cmd) & (t < t_cmd + SS_WINDOW)
out = {
    "controller": ctrl, "config": P.CONFIG, "cutoff": P.CUTOFF, "q0": S._Q0_ENV, "w0_deg_s": float(os.environ.get("CUBESAT_W0_DEG", "80")),
    "h0": S._H0, "slew_t": S.SLEW_T, "slew_deg": S.SLEW_DEG, "slew_axis": S._SLEW_AXIS,
    "seconds": seconds, "ticks": ticks, "rate_hz": S.SIM_RATE_HZ,
    "settling_s": settle, "ss_mean_deg": float(err[ss].mean()), "ss_max_deg": float(err[ss].max()),
    "jitter_p2p_deg": jit,
    "meets_req": bool(err[ss].max() <= P.REQ_ACCURACY_DEG and jit <= P.REQ_JITTER_DEG),
    "meets_accuracy": bool(err[ss].max() <= P.REQ_ACCURACY_DEG),
    "t_at_torque_limit_s": float(at_lim.sum() * dt),
    "peak_h_pct": peak_h, "hit_momentum_sat": bool(peak_h >= 99.0),
    "effort_Nms": float(onp.abs(tau_axis[1:]).sum() * dt),
    "effort_slew_Nms": float(onp.abs(tau_axis[slew]).sum() * dt),
    "effort_hold_Nms": float(onp.abs(tau_axis[ss]).sum() * dt),
    "final_err_deg": float(err[-1]), "max_err_after_cmd_deg": float(err[t >= t_cmd].max()),
    "wall_ms_per_tick": 1000 * wall / ticks,
}
if ctrl == "hybrid":
    on = onp.stack(df["ore_sat.hybrid_state"].to_numpy())[:, 0] > 0
    # only switches after the slew command count (in slew runs the goal jumps one tick after it)
    up = [i for i in onp.nonzero(on[1:] & ~on[:-1])[0] + 1 if t[i] > t_cmd]
    i = up[0] if up else None
    out.update(handoff_s=None if i is None else float(t[i] - t_cmd),
               handoff_err_deg=None if i is None else float(err[i]), handoffs_after_command=len(up),
               hybrid_rule=S.HYBRID_RULE, hybrid_err_deg=S.HYBRID_ERR_DEG,
               hybrid_rate_deg_s=S.HYBRID_RATE_DEG_S, hybrid_time_s=S.HYBRID_TIME_S)
if len(sys.argv) > 3:
    # 10 Hz series for charts; $CUBESAT_SERIES=full keeps every tick (for the video overlay)
    k = 1 if os.environ.get("CUBESAT_SERIES") == "full" else S.PLAN_TICKS
    onp.savez_compressed(sys.argv[3], t=t[::k], err=err[::k], evec=evec[::k], h=h[::k], tau=tau_axis[::k])
print(json.dumps(out))
