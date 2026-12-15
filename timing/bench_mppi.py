"""Time one MPPI plan (K=1024 samples, 30 step horizon, 4 substeps) on this machine.

    python timing/bench_mppi.py params <out.txt>          write params for the Rust port
    python timing/bench_mppi.py check <rust_binary>       Rust vs JAX on identical noise
    python timing/bench_mppi.py jax [n]                   JAX jit, single thread
    python timing/bench_mppi.py numpy [n]                 plain NumPy, single thread

Single thread: XLA's Eigen thread pool is disabled and BLAS threads are set to 1 before
jax/numpy are imported. Every number is a wall-clock time on the machine it ran on.
"""
import os

os.environ.setdefault("JAX_ENABLE_X64", "1")  # the elodin sim runs in f64
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import numpy as onp  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim"))
import mppi_attitude as M  # noqa: E402
import params as P  # noqa: E402


def prm_list():
    return [*map(float, M.J), M.TAU_CLAMP, M.H_MAX, M.I_WHEEL, M.COULOMB, M.CV, M.UMAX, M.SIGMA,
            M.LAM, M.W_ATT, M.W_TERM, M.W_RATE, M.W_U, M.W_HSAT, 1.0 if P.SIGNED_SPEED else 0.0]


def case(seed=0):
    rng = onp.random.default_rng(seed)
    q0 = rng.normal(size=4); q0 /= onp.linalg.norm(q0)
    goal = rng.normal(size=4); goal /= onp.linalg.norm(goal)
    w0 = rng.normal(size=3) * 0.02
    h0 = rng.uniform(-0.6, 0.6, 3) * M.H_MAX
    U = rng.normal(size=(M.H, 3)) * M.TAU_CLAMP * 0.5
    return q0, w0, h0, goal, U


def stats(times_us):
    t = onp.sort(onp.array(times_us))
    return {"plan_us_mean": float(t.mean()), "plan_us_median": float(onp.median(t)),
            "plan_us_p99": float(t[int(round((len(t) - 1) * 0.99))]), "plan_us_max": float(t[-1])}


def where():
    return {"machine": platform.machine(), "system": platform.system(), "python": platform.python_version(),
            "processor": platform.processor()}


def numpy_plan(q0, w0, h0, goal, U, eps):
    """NumPy mirror of mppi_attitude.plan (vectorised over the K samples)."""
    Jn = onp.array(M.J)

    def qmul(a, b):
        ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
        bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
        return onp.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                          aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)

    def reward(q, w, u, h):
        e = qmul(q * onp.array([-1, -1, -1, 1.0]), goal[None])
        return -(M.W_ATT * 4 * (e[:, :3] ** 2).sum(1) + M.W_RATE * (w ** 2).sum(1)
                 + M.W_U * (u ** 2).sum(1) + M.W_HSAT * ((h / M.H_MAX) ** 4).sum(1))

    eps = eps.copy(); eps[0] = 0
    A = onp.clip(U[None] + eps, -M.UMAX, M.UMAX); eps = A - U[None]
    K = eps.shape[0]
    q = onp.tile(q0, (K, 1)); w = onp.tile(w0, (K, 1)); h = onp.tile(h0, (K, 1)); R = onp.zeros(K)
    dt = M.DT_PLAN / M.NSUB
    for t in range(M.H):
        a = A[:, t]; ts = onp.zeros((K, 3))
        for _ in range(M.NSUB):
            speed = (h if P.SIGNED_SPEED else onp.abs(h)) / M.I_WHEEL
            tau = a - M.COULOMB * onp.sign(speed) - M.CV * speed
            tau = onp.where(onp.abs(h + tau * dt) < M.H_MAX, tau, 0.0)
            tau = onp.clip(tau, -M.TAU_CLAMP, M.TAU_CLAMP); h = h + tau * dt
            w = w + dt * (tau - onp.cross(w, w * Jn)) / Jn
            half = 0.5 * dt * w; n = onp.linalg.norm(half, axis=1, keepdims=True)
            dq = onp.concatenate([onp.where(n > 1e-12, onp.sin(n) / onp.maximum(n, 1e-12), 1.0) * half, onp.cos(n)], 1)
            q = qmul(q, dq); q /= onp.linalg.norm(q, axis=1, keepdims=True)
            ts += tau / M.NSUB
        R += reward(q, w, ts, h)
    R += M.W_TERM * reward(q, w, onp.zeros((K, 3)), h)
    R = onp.where(onp.isfinite(R), R, -1e9)
    wts = onp.exp((R - R.max()) / M.LAM); wts /= wts.sum()
    Un = onp.clip(U + onp.einsum("k,khm->hm", wts, eps), -M.UMAX, M.UMAX)
    return Un[0], onp.concatenate([Un[1:], onp.zeros((1, 3))])


def main():
    mode = sys.argv[1]
    cfg = {"K": M.K, "H": M.H, "nsub": M.NSUB, "dt_plan_s": M.DT_PLAN, "config": P.CONFIG}
    if mode == "params":
        open(sys.argv[2], "w").write(" ".join(repr(float(x)) for x in prm_list()) + "\n")
        return
    import jax
    import jax.numpy as jnp
    if mode == "check":
        q0, w0, h0, goal, U = case(1)
        key = jax.random.PRNGKey(7)
        eps = onp.asarray(jax.random.normal(key, (M.K, M.H, 3)) * M.SIGMA)
        u0_j, U_j = jax.jit(M.plan)(jnp.array(q0), jnp.array(w0), jnp.array(h0), jnp.array(goal), jnp.array(U), key)
        u0_n, U_n = numpy_plan(q0, w0, h0, goal, U, eps)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(" ".join(repr(float(x)) for x in [*prm_list(), *q0, *w0, *h0, *goal, *U.ravel(), *eps.ravel()]))
        out = subprocess.run([sys.argv[2], "check", f.name], capture_output=True, text=True, check=True).stdout
        os.unlink(f.name)
        r = onp.array(out.split(), float)
        ref = onp.concatenate([onp.asarray(u0_j), onp.asarray(U_j).ravel()])
        print(json.dumps({"max_abs_diff_rust_vs_jax": float(onp.abs(r - ref).max()),
                          "max_abs_diff_numpy_vs_jax": float(onp.abs(onp.concatenate([u0_n, U_n.ravel()]) - ref).max()),
                          "scale_tau_max": M.TAU_CLAMP}))
        return
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    q0, w0, h0, goal, U = case(2)
    times = []
    if mode == "jax":
        f = jax.jit(M.plan)
        args = [jnp.array(x) for x in (q0, w0, h0, goal, U)]
        key = jax.random.PRNGKey(0)
        jax.block_until_ready(f(*args, key))
        for i in range(n + 10):
            k = jax.random.fold_in(key, i)
            t0 = time.perf_counter(); jax.block_until_ready(f(*args, k)); dt = time.perf_counter() - t0
            if i >= 10:
                times.append(dt * 1e6)
        cfg["jax"] = jax.__version__
    elif mode == "numpy":
        rng = onp.random.default_rng(0)
        for i in range(n + 2):
            t0 = time.perf_counter()
            eps = rng.normal(size=(M.K, M.H, 3)) * M.SIGMA
            numpy_plan(q0, w0, h0, goal, U, eps)
            dt = time.perf_counter() - t0
            if i >= 2:
                times.append(dt * 1e6)
        cfg["numpy"] = onp.__version__
    print(json.dumps({"impl": mode, **cfg, "n_plans": n, **stats(times), **where()}))


if __name__ == "__main__":
    main()
