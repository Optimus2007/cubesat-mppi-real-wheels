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

## Hybrid: MPPI slew, LQR hold

Elodin's team suggested using MPPI for the slew and LQR for fine pointing. **It works for the slew,
not for the hold.** The hybrid meets the requirement in all 52 runs. It slews with MPPI's low effort
and holds as steadily as LQR, but holding also costs what LQR costs.

| scenario | controller | meets requirement | median settling, s | steady error, mean / worst, ° | worst jitter, ° | at torque limit, s | peak momentum, % | effort, mN m s: first 30 s / last 30 s / all 180 s |
|---|---|---|---|---|---|---|---|---|
| (a) 20 random attitudes | LQR | 20/20 | 22.4 | 0.17 / 0.27 | 0.26 | 38.1 | 100 | 49 / 22 / 161 |
| (a) 20 random attitudes | MPPI | 6/20 | 20.9 | 0.27 / 0.53 | 0.50 | 2.4 | 64 | 25 / 8 / 63 |
| (a) 20 random attitudes | **hybrid** | 20/20 | 20.7 | 0.16 / 0.25 | 0.26 | 16.9 | 62 | 25 / 22 / 135 |
| (b) 8 slews of 90° | LQR | 8/8 | 23.0 | 0.05 / 0.15 | 0.25 | 34.9 | 82 | 39 / 22 / 155 |
| (b) 8 slews of 90° | MPPI | 3/8 | 17.8 | 0.26 / 0.73 | 0.56 | 2.3 | 57 | 20 / 7 / 58 |
| (b) 8 slews of 90° | **hybrid** | 8/8 | 17.7 | 0.05 / 0.15 | 0.25 | 12.1 | 56 | 19 / 22 / 128 |
| (c) as b, wheels at 75 % | LQR | 3/8 | 30.0 (3/8 settled) | 52.46 / 119.10 | 2.26 | 20.7 | 100 | 25 / 17 / 117 |
| (c) as b, wheels at 75 % | MPPI | 0/8 | 23.6 | 0.45 / 0.86 | 0.62 | 2.1 | 100 | 25 / 15 / 102 |
| (c) as b, wheels at 75 % | **hybrid** | 8/8 | 23.8 | 0.09 / 0.21 | 0.26 | 12.4 | 100 | 26 / 21 / 137 |
| (c*) as c, torque clipped first | LQR | 8/8 | 23.8 | 0.09 / 0.22 | 0.26 | 27.7 | 100 | 30 / 21 / 145 |
| (c*) as c, torque clipped first | MPPI | 0/8 | 23.6 | 0.44 / 0.82 | 0.69 | 2.1 | 100 | 25 / 15 / 102 |
| (c*) as c, torque clipped first | **hybrid** | 8/8 | 23.8 | 0.09 / 0.21 | 0.26 | 12.4 | 100 | 26 / 21 / 137 |
| (b) at 1000 Hz | LQR | 8/8 | 24.4 | 0.03 / 0.07 | 0.10 | 26.3 | 82 | 37 / 18 / 131 |
| (b) at 1000 Hz | MPPI | 3/8 | 17.9 | 0.36 / 1.59 | 1.53 | 2.2 | 56 | 19 / 7 / 54 |
| (b) at 1000 Hz | **hybrid** | 8/8 | 17.7 | 0.02 / 0.07 | 0.10 | 5.9 | 56 | 19 / 18 / 106 |

(c\*) clips the torque before the momentum cutoff test. Settling, effort and time at the limit are
per run. "First 30 s" starts at the slew command, or at the start of the run in (a).

![Hybrid comparison](results/chart_hybrid.png)

- **Slew:** in (a) and (b) the hybrid uses about half of LQR's effort in the first 30 s and settles as
  fast as MPPI.
- **Hold:** the last 30 s cost the same as with LQR, about three times MPPI's effort. Over 180 s the
  hybrid saves 16 to 19 % against LQR in (a) and (b) but uses about twice MPPI's effort. The saving is
  made once per slew, so a longer hold dilutes it.
- **Near saturation (c):** the hybrid passes 8/8 with both cutoff orders. LQR passes 3/8 with the
  example's order, because it gets stuck. LQR's lower effort there comes from those stuck runs. With
  the torque clipped first, the hybrid saves only 6 %.

**Handoff rule:** MPPI for 30 s after the slew command, then LQR until the next command, so it cannot
chatter. I tried 15 settings of three rules (error, error and rate, fixed time) on the four tuning
cases only. All 15 passed every case, so the lowest effort decided
([data](results/hybrid_tuning.json)).

**Limits**

- 30 s was the longest time I tried, and effort was still falling, so it is not a proven optimum. It
  also only fits these slews and wheels; a slower spacecraft would need longer.
- A rule based on state is safer: handing off below 5° and 0.5°/s also passes all 52 runs, with 1 to
  8 % more effort than the fixed time ([data](results/hybrid.json)).
- All runs in this table are on Modal CPUs. MPPI's pass count depends on the machine: it passes 6/20
  and 3/8 here, 10/20 and 4/8 on the Mac above, with the same code. Its jitter sits close to the
  limit, so rounding flips single runs. LQR's counts are the same on both.
- One simulation seed per case, and not tested from an 80 °/s spin.

```bash
R="modal run sim/modal_run.py"; S="HYBRID_RULE=errrate,HYBRID_ERR_DEG=5,HYBRID_RATE_DEG_S=0.5"
$R --sets htune,tune --out scratch/runs_hybrid
python sim/aggregate.py tune_hybrid --runs scratch/runs_hybrid --out results/hybrid_tuning.json
$R --sets a,b,c,c_cf --out scratch/runs_hybrid
$R --sets b --rate 1000 --out scratch/runs_hybrid_1000hz
$R --sets a,b,c,c_cf --only hybrid --env $S --out scratch/runs_hybrid_state
$R --sets b --rate 1000 --only hybrid --env $S --out scratch/runs_hybrid_state_1000hz
python sim/hybrid_report.py
```

## Back to back slews

Elodin's team suggested testing the error + rate handoff on slews that follow each other. **The new
handoff passes as often as the old 30 s one and never switched back to MPPI inside a slew. Large wheel
momentum build-up appears only in the hybrid study's wheel model, and there it is a model error, not physics.**

**Setup:** simulation only, 10 sequences of 8 random 90° slews (seeds 1000 to 1009), the same for every
controller, at 120 Hz with the torque clipped before the momentum cutoff test for all four controllers.

- **Mode A, back to back:** the next slew starts once 2° and 0.3° per 10 s have held for 10 s (timeout 170 s).
- **Mode B, fixed time:** each slew gets 170 s and is judged on its last 30 s, as in the earlier runs.
- **Error + rate handoff:** below 5° and 0.5°/s for 0.5 s, the thresholds used before.

**Two additions to the model**

- **Gyroscopic torque:** the example leaves out the wheels' gyroscopic torque, so total momentum is not
  conserved and slews about tilted axes leave momentum in the wheels. With the torque added, a two-slew
  check conserved momentum to about 0.2 % of one wheel's capacity.
- **\*Disturbance (assumption):** the simulation has no external torque, so I also ran a constant 1 µN m,
  fixed in the body along (1,1,1). It is a rounded LEO estimate, not a measurement ([sources.md](sources.md)).

Slews that meet the requirement, by mode and starting wheel momentum:

| model | controller | A, 0 % | A, 50 % | B, 0 % | B, 50 % | momentum left after slew 1 → 8, % (B, 0 %) | highest peak, % (B, 0 %) |
|---|---|---|---|---|---|---|---|
| hybrid study model | LQR | 78/80 | 76/80 | 66/80 | 64/80 | 21 → 58 | 100 |
| hybrid study model | MPPI | 80/80 | 80/80 | 55/80 | 0/80 | 8 → 25 | 78 |
| hybrid study model | hybrid, 30 s | 80/80 | 80/80 | 67/80 | 67/80 | 9 → 24 | 77 |
| hybrid study model | hybrid, error + rate | 80/80 | 80/80 | 67/80 | 67/80 | 8 → 24 | 78 |
| + disturbance* | LQR | 78/80 | 76/80 | 67/80 | 65/80 | 21 → 58 | 100 |
| + disturbance* | MPPI | 80/80 | 80/80 | 11/80 | 0/80 | 8 → 26 | 79 |
| + disturbance* | hybrid, 30 s | 80/80 | 80/80 | 67/80 | 67/80 | 9 → 23 | 70 |
| + disturbance* | hybrid, error + rate | 80/80 | 80/80 | 68/80 | 67/80 | 7 → 22 | 70 |
| + gyroscopic torque | LQR | 80/80 | 80/80 | 69/80 | 66/80 | 0 → 0 | 82 |
| + gyroscopic torque | MPPI | 80/80 | 78/80 | 58/80 | 2/80 | 0 → 0 | 56 |
| + gyroscopic torque | hybrid, 30 s | 80/80 | 80/80 | 69/80 | 66/80 | 0 → 0 | 55 |
| + gyroscopic torque | hybrid, error + rate | 80/80 | 80/80 | 69/80 | 66/80 | 0 → 0 | 55 |
| + gyroscopic torque and disturbance* | LQR | 80/80 | 80/80 | 67/80 | 66/80 | 1 → 5 | 88 |
| + gyroscopic torque and disturbance* | MPPI | 80/80 | 79/80 | 7/80 | 1/80 | 1 → 5 | 60 |
| + gyroscopic torque and disturbance* | hybrid, 30 s | 80/80 | 80/80 | 67/80 | 66/80 | 1 → 5 | 61 |
| + gyroscopic torque and disturbance* | hybrid, error + rate | 80/80 | 80/80 | 67/80 | 66/80 | 1 → 5 | 61 |

"Momentum left" is the fullest wheel at the end of a slew, averaged over the 10 sequences.

![Wheel momentum over one sequence](results/chart_back_to_back.png)

- **Momentum:** in the hybrid study's model LQR's wheels fill up over the 8 slews, and in
  1 to 5 of 80 slews it loses the target. With the gyroscopic torque the wheels return to about 0 % after
  every slew. The assumed disturbance then adds about 5 % of capacity in 23 minutes.
- **Effort (Mode A, 0 % start, gyroscopic torque):** 27 mN m s per slew for the error + rate hybrid, 22 for
  the 30 s hybrid and MPPI, 46 for LQR. Median time to meet the requirement: 31, 31, 31 and 35 s.
- **30 s handoff in Mode A:** MPPI often meets the requirement before 30 s have passed since the command,
  so in 29 of those 80 slews this hybrid never handed off and was plain MPPI.
- **Chattering:** none, but the handoff is one-way within a slew, so it cannot happen. From 50 % with the
  gyroscopic torque, the state left the thresholds again after the handoff in 37 of 80 slews (Mode A). A
  rule without the one-way latch could chatter there.
- **Starting at 50 % with the gyroscopic torque:** every controller reaches the momentum limit in 9 or 10 of
  10 sequences. The error + rate hybrid needs a median of 58 s to meet the requirement and LQR 40 s, so the
  hybrid's advantage is gone. The handoff comes at 46 s instead of 20 s.
- **MPPI:** passes 78 to 80 of 80 in Mode A. In Mode B its jitter fails 22 to 25 of 80 slews from 0 %, 69 to 73
  with the assumed disturbance, and nearly all from 50 %.

**Caveats**

- **Mode B's shared failures come late in the run.** LQR and both hybrids mostly fail the same slews, on jitter
  just above the limit (0.31 to 0.41°). With the gyroscopic torque and a 0 % start they pass 50/50 in slews
  1 to 5, then 8, 9 and 2 of 10 in slews 6, 7 and 8. The likely cause is the attitude estimate: its two
  reference directions close from about 90° apart in slew 3 to 23° in slew 8, and its error grows.
- MPPI and the hybrids' planner do not know about the gyroscopic torque or the disturbance, and nothing was
  retuned for either.
- Mode A's test is easier than Mode B's: any 10 s window counts.
- MPPI's jitter is close to the limit and its counts change between machines, as noted above. One noise seed
  per sequence.
- The earlier results with preloaded wheels, scenario (c), also lack the gyroscopic torque. I have not rerun them.

```bash
modal run sim/modal_seq.py --cap 6 --variants plain,dist,gyro,gyro_dist   # 640 runs, about $4
python sim/seq_report.py                   # results/back_to_back.json, the table and the chart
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
  wheel model. A different MPPI design, such as a fine-pointing mode, could do better. Handing the
  hold to LQR does (see [Hybrid](#hybrid-mppi-slew-lqr-hold)).
- The wheel model has no gyroscopic coupling, so system momentum is not conserved. Only
  [Back to back slews](#back-to-back-slews) also has runs with it.
- One simulation seed per case. The starred sets ran on Modal, the rest on a Mac. In a repeat of
  (a) and (b) on Modal, LQR passed the same runs, but 13 of 28 MPPI runs changed between pass and
  fail: 10/20 became 6/20 and 4/8 became 3/8. Read MPPI's pass counts as rough.

## Credit

The simulation is Elodin's [cube-sat example](https://github.com/elodin-sys/elodin) (Apache-2.0),
patched by `sim/make_sim.py`. My code is MIT licensed.
