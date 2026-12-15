"""MPPI attitude controller for the elodin cube-sat example, with the full wheel chain model.

Update rule: Gaussian perturbations around a nominal command sequence, sample 0 kept
unperturbed, clip, roll out, softmax weights exp(R/lambda), weighted perturbation average,
shift the sequence for the next call.

Internal model (what the planner knows): rigid body Euler equations with inertia J,
quaternion kinematics, and the simulator's wheel chain (params.py): command -> wheel friction
(-c sign(speed) - b speed) -> momentum cutoff (torque dropped if |h| would reach H_MAX) ->
clip to +-TAU_MAX. Wheel momentum h is planner state, supplied by a momentum observer
(the same wheel chain driven by the command, one sim tick at a time).
Not modelled: gravity gradient, sensor noise, the goal's slow drift with the orbit.
Quaternions are [x, y, z, w] like elodin.
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp

import params as P

J = jnp.array(P.J)
TAU_CLAMP = P.TAU_MAX
H_MAX = P.H_MAX
I_WHEEL = P.I_WHEEL
COULOMB, CV = P.COULOMB, P.VISCOUS
# command range; the example run used 0.04 = 20 x its clip
UMAX = float(os.environ.get("MPPI_UMAX_X", "20.0" if P.CONFIG == "example" else "2.0")) * TAU_CLAMP
NSUB = 4  # model substeps per plan step
DT_PLAN = 0.1  # s; the sim runs 120 Hz, so one plan every 12 ticks (10 Hz)
H = 30  # 3 s horizon
K = int(os.environ.get("MPPI_K", "1024"))  # samples
# Defaults: CUBESAT_CONFIG=example uses the earlier run's values; real uses the config picked
# from 36 tried on the tuning set only (results/mppi_tuning.json)
_EX = P.CONFIG == "example"
SIGMA = float(os.environ.get("MPPI_SIGMA_X", "4.0" if _EX else "0.0625")) * TAU_CLAMP
LAM = float(os.environ.get("MPPI_LAM", "0.01" if _EX else "0.00001"))
W_ATT, W_TERM = 1.0, 20.0
W_RATE = float(os.environ.get("MPPI_WRATE", "4.0"))
W_U = float(os.environ.get("MPPI_WU", "1e3")) * (0.002 / TAU_CLAMP) ** 2  # scale-free
W_HSAT = float(os.environ.get("MPPI_WHSAT", "0.0" if _EX else "0.01"))  # penalty on (|h|/H_MAX)^4


def qmul(a, b):
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jnp.stack([aw * bx + ax * bw + ay * bz - az * by,
                      aw * by - ax * bz + ay * bw + az * bx,
                      aw * bz + ax * by - ay * bx + az * bw,
                      aw * bw - ax * bx - ay * by - az * bz], -1)


def qinv(q):
    return q * jnp.array([-1.0, -1.0, -1.0, 1.0])


def wheels(h, u, dt):
    """Simulator's rw_drag + saturate_force per axis: command u -> applied torque, new h."""
    speed = (h if P.SIGNED_SPEED else jnp.abs(h)) / I_WHEEL
    tau = u - COULOMB * jnp.sign(speed) - CV * speed
    if P.CUTOFF == "clipfirst":
        tau = jnp.clip(tau, -TAU_CLAMP, TAU_CLAMP)
    tau = jnp.where(jnp.abs(h + tau * dt) < H_MAX, tau, 0.0)
    tau = jnp.clip(tau, -TAU_CLAMP, TAU_CLAMP)
    return tau, h + tau * dt


def step(q, w, u, h, dt):
    """One step for a batch: q (N,4) body->world, w (N,3) body rates, u (N,3) command,
    h (N,3) wheel momentum. Returns q, w, h, applied torque."""
    tau, h = wheels(h, u, dt)
    wdot = (tau - jnp.cross(w, w * J)) / J
    w = w + dt * wdot
    half = 0.5 * dt * w
    n = jnp.linalg.norm(half, axis=-1, keepdims=True)
    dq = jnp.concatenate([jnp.where(n > 1e-12, jnp.sin(n) / jnp.maximum(n, 1e-12), 1.0) * half,
                          jnp.cos(n)], -1)
    q = qmul(q, dq)
    q = q / jnp.linalg.norm(q, axis=-1, keepdims=True)
    return q, w, h, tau


def att_err2(q, goal):
    """Squared attitude error angle, small angle form 4*|vec(q^-1 goal)|^2."""
    e = qmul(qinv(q), goal[None])
    return 4.0 * jnp.sum(e[..., :3] ** 2, -1)


def reward(q, w, u, h, goal):
    return -(W_ATT * att_err2(q, goal) + W_RATE * jnp.sum(w**2, -1) + W_U * jnp.sum(u**2, -1)
             + W_HSAT * jnp.sum((h / H_MAX) ** 4, -1))


def plan(q0, w0, h0, goal, U, key):
    """q0 (4,), w0 (3,), h0 (3,) wheel momentum, goal (4,), U (H,3) nominal command
    -> (u0 (3,), U shifted (H,3))."""
    eps = jax.random.normal(key, (K, H, 3)) * SIGMA
    eps = eps.at[0].set(0.0)  # keep the unperturbed nominal as a candidate
    A = jnp.clip(U[None] + eps, -UMAX, UMAX)
    eps = A - U[None]  # effective (post clip) perturbation

    def body(carry, a_t):
        q, w, h, R = carry
        tau_sum = jnp.zeros_like(a_t)
        for _ in range(NSUB):
            q, w, h, tau = step(q, w, a_t, h, DT_PLAN / NSUB)
            tau_sum = tau_sum + tau / NSUB
        R = R + reward(q, w, tau_sum, h, goal)
        return (q, w, h, R), None

    q = jnp.broadcast_to(q0, (K, 4))
    w = jnp.broadcast_to(w0, (K, 3))
    h = jnp.broadcast_to(h0, (K, 3))
    (q, w, h, R), _ = jax.lax.scan(body, (q, w, h, jnp.zeros(K)), jnp.swapaxes(A, 0, 1))
    R = R + W_TERM * reward(q, w, jnp.zeros((K, 3)), h, goal)
    R = jnp.where(jnp.isfinite(R), R, -1e9)
    wts = jax.nn.softmax((R - R.max()) / LAM)
    U = jnp.clip(U + jnp.einsum("k,khm->hm", wts, eps), -UMAX, UMAX)
    return U[0], jnp.concatenate([U[1:], jnp.zeros((1, 3))], 0)
