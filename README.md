# Real CubeSat wheels in Elodin's cube-sat example: does MPPI still beat LQR?

**No.** With a real wheel and a real mission requirement, the example's LQR wins. MPPI does not
saturate the torque limit, but its pointing is not steady enough.

Dan Driscoll (Elodin) suggested this test after an earlier comparison on the example's own wheels.
It puts a CubeSpace CubeWheel Medium (10.8 mNms, 1.0 mNm) on a MinXSS-sized 3U CubeSat and applies
the MinXSS-1 requirement: 2° accuracy and 0.3° jitter per 10 s. Every number is cited in
[sources.md](sources.md).

## Results

| scenario | controller | meets requirement | median settling, s (runs settled) | error in last 30 s, mean / worst, ° | time at torque limit, s | peak wheel momentum, % | runs saturated | effort, N m s |
|---|---|---|---|---|---|---|---|---|
| (a) 20 random attitudes, from rest | LQR | 20/20 | 22.4 (20/20) | 0.17 / 0.27 | 38.1 | 100 | 4 | 0.161 |
| (a) 20 random attitudes, from rest | MPPI | 10/20 | 20.9 (20/20) | 0.27 / 0.60 | 2.4 | 64 | 0 | 0.063 |
| (b) 8 slews of 90°, then hold | LQR | 8/8 | 23.0 (8/8) | 0.05 / 0.15 | 34.9 | 82 | 0 | 0.155 |
| (b) 8 slews of 90°, then hold | MPPI | 4/8 | 17.8 (8/8) | 0.31 / 1.22 | 2.1 | 56 | 0 | 0.057 |
| (c) as b, wheels preloaded to 75 % | LQR | 3/8 | 30.0 (3/8) | 52.46 / 119.10 | 20.7 | 100 | 3 | 0.117 |
| (c) as b, wheels preloaded to 75 % | MPPI | 0/8 | 23.6 (8/8) | 0.44 / 0.76 | 2.1 | 100 | 3 | 0.102 |
| (a*) as a, torque clipped first | LQR | 20/20 | 21.9 (20/20) | 0.17 / 0.27 | 37.9 | 100 | 4 | 0.161 |
| (a*) as a, torque clipped first | MPPI | 8/20 | 20.9 (20/20) | 0.27 / 0.50 | 2.4 | 64 | 0 | 0.063 |
| (b*) as b, torque clipped first | LQR | 8/8 | 23.0 (8/8) | 0.05 / 0.15 | 35.1 | 83 | 0 | 0.156 |
| (b*) as b, torque clipped first | MPPI | 4/8 | 17.8 (8/8) | 0.34 / 1.57 | 2.4 | 57 | 0 | 0.058 |
| (c*) as c, torque clipped first | LQR | 8/8 | 23.8 (8/8) | 0.09 / 0.22 | 27.7 | 100 | 8 | 0.145 |
| (c*) as c, torque clipped first | MPPI | 0/8 | 23.6 (8/8) | 0.45 / 0.86 | 2.1 | 100 | 3 | 0.102 |
| 5 attitudes, 80 °/s initial spin | LQR | 4/5 | 83.1 (4/5) | 17.85 / 180.00 | 93.6 | 100 | 1 | 0.245 |
| 5 attitudes, 80 °/s initial spin | MPPI | 0/5 | never | 90.94 / 180.00 | 8.9 | 100 | 5 | 0.147 |
| example wheels and inertia, 80 °/s spin | LQR | 3/20 | 21.4 (5/20) | 2.21 / 2.92 | 12.6 | 64 | 0 | 0.149 |
| example wheels and inertia, 80 °/s spin | MPPI | 0/20 | 178.5 (16/20) | 1.56 / 3.57 | 180.0 | 58 | 0 | 1.062 |

Each run is 180 s. Settling means staying within 2°. "Saturated" means a wheel reached 99 % of its
momentum capacity. Time at limit and effort are means per run.

![Scorecard](results/chart_scorecard.png)
![One slew](results/chart_slew.png)

- **Why MPPI fails:** in scenarios a, b and c it always ends within 2°, and every failure is the
  jitter limit. LQR's steady error is lower in all 28 runs of a and b.
- **What MPPI does better:** it uses less wheel effort in all 28 of those runs and spends about 2 s
  at the torque limit, against 35 to 38 s for LQR.
- **Near momentum saturation:** at the example's 120 Hz, LQR gets stuck far from the target in 5 of 8
  runs of (c); at 1000 Hz it does not (see [below](#slow-motion-comparison)). The example
  tests the momentum cutoff before it clips the torque, so a large command can be refused while the
  wheel still has room. With the clip first (`CUBESAT_CUTOFF=clipfirst`, starred rows), LQR passes 8/8
  and MPPI still passes 0/8.
- **80 °/s initial spin:** too much for these wheels. MPPI loses control in 5/5 runs, LQR in 1/5.

## Timing

One MPPI plan (1024 samples, 30 steps), single thread on an Apple M2 MacBook Air. This is **not**
flight hardware.

| version | median | p99 | share of one 8.33 ms control tick |
|---|---|---|---|
| Rust | 4.57 ms | 4.76 ms | 55 % |
| JAX (jit) | 5.70 ms | 6.93 ms | 68 % |
| NumPy | 19.15 ms | 20.81 ms | 230 % |

The example's control loop runs at 120 Hz (`examples/cube-sat/main.py` line 44). The earlier 269 µs
figure was a 3,229 µs plan averaged over the 12 ticks between plans, not the time of one plan. On this
Mac the JAX and Rust plans fit inside one tick; the NumPy plan does not, but fits the 100 ms between plans.

Nothing was timed on an Aleph. The Aleph Template's Python tests pass and its `hello-service` builds
for aarch64 Linux, but deploying needs the board.

![Timing](results/chart_timing.png)

## Slow-motion comparison

A side-by-side video of both controllers on the same slews, rendered in the Elodin editor and slowed to
0.1x at the key moments. It has two parts:

1. **One 90° slew from (b), physics at 1000 Hz.** LQR runs every tick. MPPI keeps its 100 ms replan
   period and holds its command in between. MPPI gets there first; LQR overshoots, then holds steadier.
2. **One slew from (c) at the example's 120 Hz**, with its original cutoff order, where LQR gets stuck.

Scenarios (b) and (c) at 1000 Hz, all 16 slews (Modal CPU, [data](results/summary_1000hz.json)):

| scenario | LQR meets requirement, 120 Hz → 1000 Hz | MPPI meets requirement, 120 Hz → 1000 Hz |
|---|---|---|
| (b) slews of 90° | 8/8 → 8/8 | 4/8 → 3/8 |
| (c) wheels preloaded to 75 % | **3/8 → 8/8** | 0/8 → 0/8 |

- **Same conclusion in (b):** MPPI always ends within 2°, and every failure is the jitter limit.
- **Different in (c):** LQR no longer gets stuck. The cutoff tests *command × time step* before clipping,
  and LQR's command at 90° error is about 560 times the wheel's limit. At 120 Hz it is refused with up
  to 43 % of the wheel's capacity still free, at 1000 Hz only within the last 5 %.

In the view, the wheels are drawn oversized. The rods on their axes show torque, and the overlay says when
the spin is drawn slower than real. To regenerate it you need the
[Elodin editor](https://github.com/elodin-sys/elodin/releases/tag/v0.23.0) 0.23.0 and ffmpeg. Keep the
work folder off exFAT drives, and leave part of the two editor windows uncovered while it captures.

```bash
export ELODIN_BIN=/path/to/elodin WORK=$TMPDIR/elodin_video
python video/record_runs.py $WORK                  # 4 runs with their databases, about 550 MB
python video/render_side_by_side.py capture $WORK  # editor frames, can be rerun to fill gaps
python video/render_side_by_side.py encode $WORK   # media/*.mp4 and *.gif
rm -r $WORK
modal run sim/modal_run.py --sets b,c --rate 1000 --out scratch/runs_1000hz   # the table above
python sim/aggregate.py eval --runs scratch/runs_1000hz --out results/summary_1000hz.json
```

## Run it

```bash
python3.13 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
bash scripts/get_upstream.sh                       # fetch the example, build sim/cubesat_sim.py
python sim/run_all.py a --workers 3                # sets: a b c a80 a_ex a_cf b_cf c_cf
modal run sim/modal_run.py --sets a_cf,b_cf,c_cf   # or on Modal (pip install modal)
python sim/aggregate.py eval
python timing/run_timing.py
python sim/charts.py && python sim/make_report.py
```

Elodin writes 8 GB sparse files to the temp folder. Keep that folder off exFAT drives, where each run
takes about 64 GB.

## Limitations

- Wheel friction is an upper bound derived from the datasheet's power-vs-speed table.
- The 3U inertia is a uniform-box estimate; MinXSS does not publish its own.
- Jitter is checked on all three axes. MinXSS requires it on two.
- LQR is as shipped. MPPI was tuned over 36 configurations on separate attitudes, with the example's
  wheel model. A different MPPI design, such as a fine-pointing mode, could do better.
- The wheel model has no gyroscopic coupling, so system momentum is not conserved.
- One simulation seed per case. The starred sets ran on Modal, the rest on a Mac. In a repeat of one
  case on both, LQR agreed to 9 digits; MPPI's worst error was 0.73° and 0.82°, failing both times.

## Credit

The simulation is Elodin's [cube-sat example](https://github.com/elodin-sys/elodin) (Apache-2.0),
patched by `sim/make_sim.py`. My code is MIT licensed.
