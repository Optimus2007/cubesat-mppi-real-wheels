"""One sequence of 90 deg slews, headless. Configure with environment variables (see make_sim.py):

    CUBESAT_SEQ_AXES=... python sim/run_seq.py <lqr|mppi|hybrid> [series_out.npz]

prints one JSON line. Pointing is the TRUE attitude against the commanded target, as in run_one.py.
Per slew:
  met_after_s   time from the command until 2 deg and 0.3 deg per 10 s have both held for a full 10 s
                window (so at least 10 s; checked every 0.5 s; in b2b mode this triggers the next slew);
                null if never within the time window
  passes        b2b: met_after_s is not null. fixed: over the last 30 s of the slew's window the error
                stays <= 2 deg and every 10 s window has <= 0.3 deg jitter (the test in run_one.py)
  peak_h_pct    max |wheel momentum| / capacity during the slew, any wheel
  end_h_pct     signed momentum of the three wheels at the end of the slew, % of capacity
  cutoff_events times any wheel's torque was switched off by the momentum cutoff (rising edges)
  effort_Nms    sum over wheels of integral |applied torque| dt
  handoffs / back_to_mppi   hybrid only: switches to LQR / back to MPPI inside the slew
  trigger_lost  hybrid only: after the handoff, times the estimated state left the error + rate
                thresholds again, i.e. what a rule without the latch would have reacted to
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ctrl = sys.argv[1]
os.environ["CUBESAT_CONTROLLER"] = ctrl
os.environ.setdefault("CUBESAT_Q0", "goal")
os.environ.setdefault("CUBESAT_W0_DEG", "0")
import cubesat_sim as S  # noqa: E402
import params as P  # noqa: E402

dt, N = S.SIM_TIME_STEP, len(S.SEQ_AXES)
hz = round(1 / dt)
limit = int(round((S.SEQ_T0 + N * S.SEQ_WINDOW_S) * hz)) + 2
ex = S.w.build(S.system, simulation_rate=1.0 / dt, start_timestamp=S.START_TIMESTAMP_US,
               backend="jax-cpu", optimize=True, db_path=os.environ.get("CUBESAT_DB") or None)
t0 = time.perf_counter()
ex.run(1)
t_compile = time.perf_counter() - t0
ticks = 1
t0 = time.perf_counter()
while ticks < limit:
    k = min(60 * hz if S.SEQ_MODE == "b2b" else limit, limit - ticks)
    ex.run(k)
    ticks += k
    if S.SEQ_MODE == "b2b" and ex.history(["ore_sat.seq_state"])["ore_sat.seq_state"].to_numpy()[-1][0] > N:
        break
wall = time.perf_counter() - t0
rw = [f"rw_{i}" for i in (1, 2, 3)]
df = ex.history(["ore_sat.world_pos", "ore_sat.world_vel", "ore_sat.goal", "ore_sat.seq_state", "ore_sat.att_est",
                 "ore_sat.ang_vel_est", "ore_sat.hybrid_state"]
                + [f"{r}.rw_force" for r in rw] + [f"{r}.rw_ang_momentum" for r in rw])


def col(name):
    return np.stack(df[name].to_numpy())


def unit(q):
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def qerr(a, b):
    """a^-1 * b with w >= 0: small angle error per body axis and error angle, deg."""
    ax, ay, az, aw = (a * np.array([-1, -1, -1, 1.0])).T
    bx, by, bz, bw = b.T
    e = np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                  aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], 1)
    e = e * np.where(e[:, 3:4] < 0, -1, 1)
    return np.degrees(2 * e[:, :3]), np.degrees(2 * np.arccos(np.clip(e[:, 3], 0, 1)))


q, goal, qest = unit(col("ore_sat.world_pos")[:, :4]), unit(col("ore_sat.goal")), unit(col("ore_sat.att_est"))
seq, hyb = col("ore_sat.seq_state"), col("ore_sat.hybrid_state")
tau = np.stack([col(f"{r}.rw_force")[:, i] for i, r in enumerate(rw)], 1)
h = np.stack([col(f"{r}.rw_ang_momentum")[:, i] for i, r in enumerate(rw)], 1)
# seq_goal sets the goal at the end of a tick, before the body moves, so the error it judges is this
# row's goal against the previous row's attitude; one tick (8 ms) does not matter for the metrics
evec, err = qerr(q, goal)
est_err = qerr(qest, q)[1]
ang_est, rate_est = qerr(qest, goal)[1], np.degrees(np.linalg.norm(col("ore_sat.ang_vel_est"), axis=1))
t = np.arange(len(q)) * dt
off = (tau == 0.0) & (t[:, None] > 1.0)
off_edge = (off[1:] & ~off[:-1]).any(1)
B, W, JW = hz // 2, S.SEQ_BLOCKS, int(P.REQ_JITTER_WINDOW_S * hz)


def jitter(e):
    return max(float((e[i:i + JW].max(0) - e[i:i + JW].min(0)).max())
               for i in range(0, max(1, len(e) - JW + 1), S.PLAN_TICKS))


slews = []
for n in range(1, N + 1):
    rows = np.nonzero(seq[:, 0] == n)[0]
    if len(rows) == 0:
        break
    a, b = rows[0], rows[-1] + 1
    ev, er = evec[a:b], err[a:b]
    met = next((k * B for k in range(W, len(er) // B + 1)
                if er[(k - W) * B:k * B].max() <= P.REQ_ACCURACY_DEG
                and (ev[(k - W) * B:k * B].max(0) - ev[(k - W) * B:k * B].min(0)).max() <= P.REQ_JITTER_DEG), None)
    ended_early = (b - a) * dt < S.SEQ_WINDOW_S - 1.0  # the sim itself found the requirement met
    last = slice(max(0, len(er) - 30 * hz), None)
    hold_ok = bool(er[last].max() <= P.REQ_ACCURACY_DEG and jitter(ev[last]) <= P.REQ_JITTER_DEG)
    s = {"axis": S.SEQ_AXES[n - 1], "start_s": float(t[a]), "duration_s": float((b - a) * dt),
         "met_after_s": None if met is None else met * dt,
         "passes": bool(ended_early or met is not None) if S.SEQ_MODE == "b2b" else hold_ok,
         "last30_max_err_deg": float(er[last].max()), "last30_jitter_deg": jitter(ev[last]),
         "peak_h_pct": float(np.abs(h[a:b]).max() / P.H_MAX * 100),
         "start_h_pct": (h[a] / P.H_MAX * 100).tolist(), "end_h_pct": (h[b - 1] / P.H_MAX * 100).tolist(),
         "cutoff_events": int(off_edge[a:b].sum()), "cutoff_time_s": float(off[a:b].any(1).sum() * dt),
         "effort_Nms": float(np.abs(tau[a:b]).sum() * dt), "max_est_err_deg": float(est_err[a:b].max())}
    if ctrl == "hybrid":
        on = hyb[a:b, 0] > 0
        on[:2] = False  # the controller sees the new goal one tick later
        up, down = np.nonzero(on[1:] & ~on[:-1])[0] + 1, np.nonzero(~on[1:] & on[:-1])[0] + 1
        s.update(handoff_s=float(up[0] * dt) if len(up) else None,
                 handoff_err_deg=float(er[up[0]]) if len(up) else None,
                 handoffs=len(up), back_to_mppi=len(down))
        if len(up):
            ok = ((ang_est < 5.0) & (rate_est < 0.5))[a + up[0]:b]
            s["trigger_lost"] = int((~ok[1:] & ok[:-1]).sum())
    slews.append(s)
end = int(np.nonzero(seq[:, 0] <= N)[0][-1]) + 1
w_b = col("ore_sat.world_vel")[:, :3]
out = {"controller": ctrl, "mode": S.SEQ_MODE, "window_s": S.SEQ_WINDOW_S, "cutoff": P.CUTOFF, "h0": S._H0,
       "dist_Nm": S.DIST_NM, "gyro": S.GYRO, "rate_hz": S.SIM_RATE_HZ, "slews": slews,
       "passes": sum(s["passes"] for s in slews), "n_slews": len(slews), "sim_s": end * dt,
       "ticks": ticks, "compile_s": t_compile, "wall_s": wall}
if ctrl == "hybrid":
    out.update(hybrid_rule=S.HYBRID_RULE, hybrid_err_deg=S.HYBRID_ERR_DEG, hybrid_rate_deg_s=S.HYBRID_RATE_DEG_S,
               hybrid_time_s=S.HYBRID_TIME_S)
if len(sys.argv) > 2:
    k = B  # 2 Hz
    np.savez_compressed(sys.argv[2], t=t[:end:k], err=err[:end:k], h=h[:end:k], n=seq[:end:k, 0],
                        est_err=est_err[:end:k], lqr_on=hyb[:end:k, 0], q=q[:end:k], w=w_b[:end:k])
print(json.dumps(out))
