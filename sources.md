# Sources

Every hardware and mission number used in the simulation, where it comes from, and what was
derived or assumed. Values are used in `sim/params.py`.

## Reaction wheel: CubeSpace CubeWheel Medium

Source: CubeSpace, *CubeWheel Interface Control Document*, Ver 1.17 (02/12/2020), Table 9
"CubeWheel Medium Specifications", p. 22.
URL: https://satcatalog.s3.amazonaws.com/components/211/SatCatalog_-_CubeSpace_-_CubeWheel_Small_-_ICD.pdf?lastmod=20210716032829
(the file is named "Small" but covers the Small, Small Plus, Medium and Large wheels)

| quantity | value | status |
|---|---|---|
| maximum momentum storage | 10.8 mNms | datasheet |
| maximum torque | 1.0 mNm | datasheet |
| maximum wheel speed | ±6000 rpm | datasheet |
| supply power (battery), steady speed | 150 mW @ 500 rpm, 185 mW @ 2000 rpm, 390 mW @ 6000 rpm | datasheet |
| rotor inertia | 1.72e-5 kg m² | **derived**: 10.8 mNms / (6000 rpm in rad/s) |
| Coulomb friction torque | 0.102 mN m | **derived upper bound**, see below |
| viscous friction | 4.63e-7 N m s/rad (0.29 mN m at 6000 rpm) | **derived upper bound**, see below |
| static friction / Stribeck | not modelled | not in any datasheet found |

Friction derivation (**assumption**): P(ω) = P0 + c·ω + b·ω² is fitted exactly through the
three steady-speed power points. c is read as Coulomb friction torque and b as viscous friction.
This assumes all speed-dependent power is bearing and drag loss, with the motor and driver 100%
efficient. Real friction is therefore at most this. Total friction at 6000 rpm is 0.39 mN m,
39% of the wheel's maximum torque. P0 = 0.143 W is the speed-independent part.

Why this wheel: of the datasheets I found, the CubeWheel ICD is the only one that gives
momentum, torque, max speed and a loss figure at more than one speed (power vs speed at three
speeds). I also checked:
- Rocket Lab (Sinclair) RW-0.01, Data Sheet Version 3.0, 2024-08-02, https://rocketlabusa.com/assets/Uploads/RW-0.01-Datasheet-v3.0.pdf
  It gives 0.01 Nms nominal (0.018 Nms peak), ±1 mNm, and power at only two steady states,
  with no maximum speed or rotor inertia.
- MDA Space / Blue Canyon RWp015 product page, https://mdaspaceusa.com/components/reaction-wheels/
  It gives 0.015 Nms, 0.004 Nm and 0.13 kg, with no loss figure.

Why the Medium size: it is the CubeWheel whose torque gives a MinXSS-sized 3U roughly
MinXSS's default slew acceleration. 1.0 mN m / 0.0369 kg m² = 0.027 rad/s² = 1.55 °/s² about
a transverse axis, against the 1 °/s² default below. The Large (30.6 mNms, 2.3 mNm) would
leave much more margin.

## Mission: MinXSS-1 (3U CubeSat, LASP / CU Boulder)

Source: J. P. Mason et al., "MinXSS-1 CubeSat On-Orbit Pointing and Power Performance: The
First Flight of the Blue Canyon Technologies XACT 3-axis Attitude Determination and Control
System", Journal of Small Satellites 6(3), 651-662 (2017). arXiv:1706.06967,
https://arxiv.org/abs/1706.06967

| quantity | value | where |
|---|---|---|
| pointing accuracy requirement | 2° (3σ) | Sec. 2.1 and Table 1 |
| pointing knowledge requirement | 0.05° (3σ) | Sec. 2.1 (not tested here: this sim scores true attitude) |
| jitter requirement | 0.3° per 10 s (3σ), Y and Z axes | Sec. 2.3 and Table 1 (3° instrument FOV, 10 s integration) |
| agility requirement | none ("MinXSS has no explicit requirement for agility") | Sec. 2.4 |
| default slew limits (flight software) | 1 °/s² peak acceleration, 6 °/s peak rate | Sec. 2.4 |
| measured accuracy on orbit | 0.0042°, 0.0117°, 0.0060° (3σ, X/Y/Z) | Sec. 2.1 (with BCT XACT, not these wheels) |

How the requirement is applied here:
- **Accuracy:** the maximum true pointing error over the last 30 s must be ≤ 2°. This is a
  stricter test than 3σ.
- **Jitter:** the peak-to-peak change of each body-axis error component within any 10 s window
  of the last 30 s must be ≤ 0.3°. MinXSS applies this to the Y and Z axes only. Here it is
  applied to all three axes, which is stricter.

## Spacecraft inertia: MinXSS-sized 3U (estimate)

| quantity | value | source |
|---|---|---|
| mass | 3.5112 kg (3511.2 g total) | J. P. Mason et al., "Miniature X-Ray Solar Spectrometer (MinXSS): A Science-Oriented, University 3U CubeSat", J. Spacecraft and Rockets 53(2) (2016), arXiv:1508.05354, Table 1, https://arxiv.org/abs/1508.05354 |
| envelope | 100 × 100 × 340.5 mm | CubeSat Design Specification Rev. 14.1 (2022-02-09): "A 1U CubeSat is a 10 cm cube" (Sec. 1.1) and 3U length 340.5 mm (change log), https://www.nasa.gov/wp-content/uploads/2018/01/cubesatdesignspecificationrev14_12022-02-09.pdf |
| inertia J (x, y, z) | 0.0369, 0.0369, 0.00585 kg m² | **estimate**: uniform-density solid box, long axis = body z |

MinXSS's real inertia is not published in either paper. Real mass is not uniform, so this
estimate is only good to perhaps tens of percent. For comparison, the Elodin example's OreSat
model is (0.0152, 0.0146, 0.0062) kg m² at 2.825 kg.

## Disturbance torque (assumption, back to back slews only)

The simulation has no external torque. The disturbance runs add a constant 1e-6 N m, fixed in the body and
split equally over the three axes. This is an **assumption**: a rounded worst case for a 3U in LEO with every
part aligned and constant, which real torques are not.

| part | size | source |
|---|---|---|
| aerodynamic drag | up to 6e-7 N m | CubeSat attitude study, arXiv:2408.00176, https://arxiv.org/abs/2408.00176 (upper limit it cites) |
| gravity gradient | 5.6e-8 N m | same paper, at 300 km |
| residual magnetic dipole | about 5e-7 N m | **estimate**: assumed 0.01 A m² in a 5e-5 T field |
| solar pressure | about 5e-9 N m | **estimate**: 4.5e-6 Pa x 1.5 x 0.034 m² x 0.02 m |

## Elodin example and Aleph

- Elodin monorepo, Apache-2.0: https://github.com/elodin-sys/elodin at commit
  `66345801b1f61128d84c51aa494cac1cee3e13a8` (2026-12-12). `examples/cube-sat/main.py` is
  unchanged since `1c74c99`, the commit my earlier MPPI run used.
- Control loop rate: `SIM_TIME_STEP = 1.0 / 120.0` (main.py line 44), used as
  `simulation_rate=1.0 / SIM_TIME_STEP` (line 768). The example's `control` system is in the
  per-tick pipeline (line 758), so it runs at 120 Hz with an 8.33 ms period.
- Example wheel numbers being replaced: torque clip 0.002 N m (line 18), momentum cutoff
  0.04 N m s (line 473), wheel inertia 0.185·(0.05/2)²/2 (line 440), friction coefficients
  (lines 446-449), inertia `j` (line 356), mass 2825.2 g (line 543), and the initial spin of
  80 °/s about (1,1,1) (line 17).
- Aleph hardware: "an Nvidia Orin NX SoM" and an "STM32H747 microcontroller" expansion board,
  per Elodin `docs/public/content/home/aleph/setup.md` (line 32 onward).
- NVIDIA Orin NX CPU (Arm Cortex-A78AE): https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin-nx/
- Aleph Template: https://github.com/elodin-sys/aleph-template-project. Its README lists the
  prerequisites as Determinate Systems Nix, an aarch64-linux builder (or building on the
  Aleph), and "network or USB-Ethernet access to an Aleph".
