"""Physical parameters for the two configurations. Every number has a source; see sources.md.

CUBESAT_CONFIG=real    (default) CubeSpace CubeWheel Medium wheels on a MinXSS-sized 3U body
CUBESAT_CONFIG=example the numbers shipped in elodin examples/cube-sat/main.py (sanity check)
"""
import math
import os

CONFIG = os.environ.get("CUBESAT_CONFIG", "real")

# Order of the momentum cutoff and the torque clip in the wheel model.
#   example   as shipped: the cutoff tests the torque BEFORE the clip, so a large command can
#             be refused outright while the wheel still has room
#   clipfirst clip to the torque limit first, then test the momentum the wheel would really reach
CUTOFF = os.environ.get("CUBESAT_CUTOFF", "example")
assert CUTOFF in ("example", "clipfirst"), CUTOFF

# ---------------------------------------------------------------- real wheel
# CubeSpace CubeWheel ICD, Ver 1.17 (02/12/2020), Table 9 "CubeWheel Medium Specifications"
CW_MED_H_MAX = 10.8e-3          # "Maximum momentum storage 10.8 mNms"
CW_MED_TAU_MAX = 1.0e-3         # "Maximum torque 1.0 mNm"
CW_MED_RPM_MAX = 6000.0         # "Maximum wheel speed +- 6000 rpm"
CW_MED_POWER_W = {500.0: 0.150, 2000.0: 0.185, 6000.0: 0.390}  # "Supply power usage" (battery)

# DERIVED: rotor inertia = momentum storage / max speed (the ICD gives no rotor inertia)
CW_MED_I_ROTOR = CW_MED_H_MAX / (CW_MED_RPM_MAX * 2 * math.pi / 60)   # 1.72e-5 kg m^2


def _friction_from_power(power):
    """DERIVED, ASSUMED upper bound. Fit P(w) = P0 + c w + b w^2 exactly through the three
    steady-speed power points and read c as Coulomb friction torque [N m] and b as viscous
    friction [N m s/rad]. Assumes all speed dependent power is bearing/drag loss (motor and
    driver 100 % efficient), so the real friction is at most this."""
    w = [r * 2 * math.pi / 60 for r in sorted(power)]
    p = [power[r] for r in sorted(power)]
    # 3x3 solve by Cramer's rule (no numpy needed at import)
    A = [[1.0, wi, wi * wi] for wi in w]

    def det(m):
        return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))

    d = det(A)
    sol = []
    for k in range(3):
        m = [row[:] for row in A]
        for i in range(3):
            m[i][k] = p[i]
        sol.append(det(m) / d)
    return sol  # P0 [W], c [N m], b [N m s/rad]


CW_MED_P0, CW_MED_COULOMB, CW_MED_VISCOUS = _friction_from_power(CW_MED_POWER_W)

# ---------------------------------------------------------------- real body
# MinXSS-1 total mass 3511.2 g: Mason et al. 2016, arXiv:1508.05354, Table 1
MINXSS_MASS = 3.5112
# 3U envelope: CubeSat Design Specification Rev 14.1, 1U = 10 cm cube (sec. 1.1),
# 3U length 340.5 mm (change log)
BOX = (0.100, 0.100, 0.3405)
# ESTIMATE: uniform density solid box, long axis = body z (the example's z is also the
# low inertia axis). MinXSS's real inertia is not published.
MINXSS_J = (
    MINXSS_MASS * (BOX[1] ** 2 + BOX[2] ** 2) / 12,
    MINXSS_MASS * (BOX[0] ** 2 + BOX[2] ** 2) / 12,
    MINXSS_MASS * (BOX[0] ** 2 + BOX[1] ** 2) / 12,
)

# ---------------------------------------------------------------- example numbers
# elodin examples/cube-sat/main.py @ 66345801: rw_force_clamp (l.18), momentum cutoff 0.04
# (l.473), wheel inertia 0.185*(0.05/2)**2/2 (l.440), friction (rw_drag), j and mass (OreSat)
EX_TAU_MAX = 0.002
EX_H_MAX = 0.04
EX_I_ROTOR = 0.185 * (0.05 / 2) ** 2 / 2
EX_COULOMB = 0.0005
EX_VISCOUS = 0.00005
EX_J = (15204079.70002e-9, 14621352.61765e-9, 6237758.3131e-9)
EX_MASS = 2.8252

if CONFIG == "example":
    TAU_MAX, H_MAX, I_WHEEL = EX_TAU_MAX, EX_H_MAX, EX_I_ROTOR
    COULOMB, VISCOUS = EX_COULOMB, EX_VISCOUS
    J, MASS = EX_J, EX_MASS
    SIGNED_SPEED = False  # the example uses |h| for wheel speed
elif CONFIG == "real":
    TAU_MAX, H_MAX, I_WHEEL = CW_MED_TAU_MAX, CW_MED_H_MAX, CW_MED_I_ROTOR
    COULOMB, VISCOUS = CW_MED_COULOMB, CW_MED_VISCOUS
    J, MASS = MINXSS_J, MINXSS_MASS
    SIGNED_SPEED = True   # friction opposes the wheel's actual spin direction
else:
    raise ValueError(CONFIG)

# ---------------------------------------------------------------- mission requirement
# MinXSS pointing requirement: Mason et al. 2017, arXiv:1706.06967, Sec. 2.1 / Table 1 and 2.3
REQ_ACCURACY_DEG = 2.0       # 2 deg (3 sigma) accuracy
REQ_JITTER_DEG = 0.3         # 0.3 deg per 10 s (3 sigma), Y and Z axes
REQ_JITTER_WINDOW_S = 10.0
# MinXSS flight software default slew limits (Sec. 2.4), used only as a reference
SLEW_REF_ACCEL_DEG_S2 = 1.0
SLEW_REF_RATE_DEG_S = 6.0

if __name__ == "__main__":
    for k in ("CONFIG", "TAU_MAX", "H_MAX", "I_WHEEL", "COULOMB", "VISCOUS", "J", "MASS",
              "CW_MED_P0"):
        print(k, globals()[k])
