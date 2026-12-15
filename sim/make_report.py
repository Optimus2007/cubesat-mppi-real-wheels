"""Build report.pdf (one page) from results/*.json and results/chart_*.png.

    python sim/make_report.py
"""
import json
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

S = json.load(open("results/summary.json"))
T = json.load(open("results/timing.json"))
INK, INK2 = "#1f1f1f", "#6b6b6b"


def row(k, c):
    s = S[k][c]
    st = s["settling_s"]
    return [f"{s['meets_requirement']}/{s['n_runs']}",
            f"{st['median']:.1f}" if st else "never",
            f"{s['ss_mean_deg']['mean']:.2f} / {s['ss_max_deg']['max']:.2f}",
            f"{s['t_at_torque_limit_s']['mean']:.1f}",
            f"{s['peak_h_pct']['max']:.0f}",
            f"{s['runs_hit_momentum_saturation']}",
            f"{s['effort_Nms']['mean']:.3f}"]


names = {"a": "(a) 20 attitudes, from rest", "b": "(b) 8 x 90° slew + hold", "c": "(c) as b, wheels at 75 %",
         "c_cf": "(c*) as c, torque clipped first",
         "a_ex": "example wheels (baseline)"}
cells, rlab = [], []
for k in ("a", "b", "c", "c_cf", "a_ex"):
    if k in S:
        for c in ("lqr", "mppi"):
            cells.append(row(k, c))
            rlab.append(f"{names[k]} · {c.upper()}")
cols = ["meets req.", "settle (s, med.)", "error (°)*", "at limit (s)",
        "peak |h| (%)", "runs saturated", "effort (N m s)"]


def tline(impl, where):
    for r in T["runs"]:
        if r["impl"] == impl and r["measured_on"].startswith(where):
            return r
    return None


jm, rm, ja = tline("jax", "Apple"), tline("rust", "Apple"), tline("jax", "aarch64")
ra = tline("rust", "aarch64")

fig = plt.figure(figsize=(8.27, 11.69))
fig.text(0.06, 0.965, "Real CubeSat wheels in Elodin's cube-sat example: does MPPI still beat LQR?",
         fontsize=12, weight="bold", color=INK)
fig.text(0.06, 0.935, "CubeSpace CubeWheel Medium (10.8 mNms, 1.0 mNm) x3 on a MinXSS-sized 3U; MinXSS requirement "
         "2° accuracy\nand 0.3°/10 s jitter (3σ). Follows a suggestion by Dan Driscoll (Elodin).",
         fontsize=8, color=INK2)

a, b, c = S["a"], S["b"], S["c"]
cf = S["c_cf"]
jit = {k: sum(r["jitter_p2p_deg"] > 0.3 for r in S[k]["rows"] if r["run"].startswith("mppi")) for k in ("a", "b", "c")}
lines = [
    f"• No: with real wheels LQR wins. Random attitudes (a): LQR meets the requirement in {a['lqr']['meets_requirement']}/20, "
    f"MPPI in {a['mppi']['meets_requirement']}/20. 90° slews (b): {b['lqr']['meets_requirement']}/8 and "
    f"{b['mppi']['meets_requirement']}/8.",
    f"• MPPI stays inside 2° in every a, b and c run; it misses the 0.3°/10 s jitter limit ({jit['a']}/20, {jit['b']}/8, "
    f"{jit['c']}/8 runs).",
    f"• It is not torque saturation: in (a) MPPI is at the torque limit {a['mppi']['t_at_torque_limit_s']['mean']:.1f} s per run, "
    f"LQR {a['lqr']['t_at_torque_limit_s']['mean']:.0f} s, and MPPI uses "
    f"{100 * (1 - a['mppi']['effort_Nms']['mean'] / a['lqr']['effort_Nms']['mean']):.0f} % less effort.",
    f"• Wheels preloaded to 75 % (c): LQR {c['lqr']['meets_requirement']}/8, MPPI {c['mppi']['meets_requirement']}/8. The "
    f"example tests the momentum cutoff before clipping torque, which can lock LQR out; clipping first (c*) gives LQR "
    f"{cf['lqr']['meets_requirement']}/8, MPPI {cf['mppi']['meets_requirement']}/8.",
]
if jm and rm:
    lines.append(f"• Timing, Apple M2 single thread (not flight hardware): one MPPI plan {jm['plan_us_median']/1000:.2f} ms "
                 f"in JAX, {rm['plan_us_median']/1000:.2f} ms in Rust; the example's control tick is 8.33 ms "
                 f"(120 Hz). The earlier 269 µs was a 3,229 µs plan averaged over 12 ticks, not one plan.")
if ja and ra:
    lines.append(f"• Same on an aarch64 Linux VM on the M2: JAX {ja['plan_us_median']/1000:.2f} ms, Rust "
                 f"{ra['plan_us_median']/1000:.2f} ms. Aleph/Orin NX not measured (needs the board).")
y = 0.915
for ln in lines:
    w = textwrap.wrap(ln, 125, subsequent_indent="   ")
    fig.text(0.06, y, "\n".join(w), fontsize=8, color=INK, va="top")
    y -= 0.0125 * len(w) + 0.004

ax = fig.add_axes([0.27, 0.585, 0.69, 0.185])
ax.axis("off")
tb = ax.table(cellText=cells, rowLabels=rlab, colLabels=cols, loc="center", cellLoc="center", bbox=[0, 0, 1, 1])
tb.auto_set_font_size(False)
tb.set_fontsize(6)
for (r, cc), cell in tb.get_celld().items():
    cell.set_edgecolor("#dddddd")
    if r == 0:
        cell.set_text_props(weight="bold")

for i, (png, box) in enumerate((("results/chart_slew.png", [0.06, 0.315, 0.88, 0.26]),
                                ("results/chart_scorecard.png", [0.06, 0.105, 0.88, 0.2]))):
    ax = fig.add_axes(box)
    ax.imshow(mpimg.imread(png))
    ax.axis("off")

lim = ("Limitations: wheel friction is an upper bound derived from the datasheet's power-vs-speed table; 3U inertia is a "
       "uniform-box estimate; the wheel model has no gyroscopic coupling, so system momentum is not conserved; a, b, c ran "
       "on a Mac and c* on Modal; MPPI was tuned (36 configs, separate attitudes), LQR is as shipped; one sim seed per case. "
       "*Error: mean / worst over the last 30 s. Sources and code: README.md, sources.md.")
fig.text(0.06, 0.09, textwrap.fill(lim, 150), fontsize=6.5, color=INK2, va="top")
fig.savefig("report.pdf")
print("wrote report.pdf")
