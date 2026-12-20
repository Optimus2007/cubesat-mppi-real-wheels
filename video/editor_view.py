"""Elodin editor schematic for one recorded run: satellite, spinning wheels, torque rods, target.

    python video/editor_view.py out.kdl

The wheels are animated exactly like the drone example's rotors: the sim integrates each wheel's
speed into an unwrapped angle (rw_N.rw_angle, degrees) and ui.joint() turns the named GLB node.
"""
import os
import sys

import numpy as np
from elodin import ui

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim"))

# Wheels are drawn turning at this fraction of their true speed. At full speed (100 rev/s) even a
# 0.1x replay would turn 120 deg per video frame and look random. The overlay states the factor.
# (The cinematic viewport hides vector arrows, so torque is shown with rods, see make_glb.py.)
SPIN_SCALE = float(os.environ.get("VIDEO_SPIN_SCALE", "0.1"))
ROD_ARM = 100.0  # pivot distance of the torque rods in make_glb.py
ROD_TRAVEL = 0.6  # how far a rod slides out at the torque limit (1 unit = the 10 cm body width)
# camera offset in the body axes of the start attitude: x towards the viewer, -y away from Earth
CAM = np.array([float(v) for v in os.environ.get("VIDEO_CAM", "5.3,-2.8,2.4").split(",")])


# editor window: x, y, width, height in percent of the screen
RECT = tuple(int(v) for v in os.environ.get("VIDEO_RECT", "0,25,45,75").split(","))


def rotate(q, v):
    u, w = np.array(q[:3]), q[3]
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def build():
    import cubesat_sim as S
    import params as PRM
    q0 = np.array(S.Q_GOAL0.vector())
    cam = rotate(q0, CAM)
    up = rotate(q0, np.array([0.0, -1.0, 0.0]))
    vec = lambda v: "(" + ", ".join(f"{float(x):.6f}" for x in v) + ")"  # noqa: E731
    at = lambda v: f"ore_sat.world_pos.translate_world({', '.join(f'{float(x):.5f}' for x in v)})"  # noqa: E731
    target = "(" + ", ".join([f"ore_sat.goal[{i}]" for i in range(4)]
                             + [f"ore_sat.world_pos[{i}]" for i in (4, 5, 6)]) + ")"
    k = SPIN_SCALE
    axes = [f"(rw_1.rw_angle * {k}, 0, 0)", f"(0, rw_2.rw_angle * {k}, 0)",
            f"(0, 0, rw_3.rw_angle * {k})"]
    # torque rods: turning Torque_N about body y, z, x by a small angle slides it along x, y, z
    deg = np.degrees(ROD_TRAVEL / ROD_ARM) / PRM.TAU_MAX
    rods = [f"(0, rw_1.rw_force[0] * {deg:.4f}, 0)", f"(0, 0, rw_2.rw_force[1] * {deg:.4f})",
            f"(rw_3.rw_force[2] * {deg:.4f}, 0, 0)"]
    return ui.schematic(
        ui.viewport(name="CubeSat", fov=45.0, near=0.1, active=True, show_grid=False, cinematic=True,
                    show_view_cube=True, bloom=ui.bloom(intensity=0.08),
                    pos=at(cam), look_at=at(np.zeros(3)), up=vec(up)),
        ui.object_3d("ore_sat.world_pos", mesh=ui.glb("cubesat_wheels.glb"), orientation="absolute",
                     animate=[ui.joint(f"Wheel_{i + 1}", axes[i]) for i in range(3)]
                     + [ui.joint(f"Torque_{i + 1}", rods[i]) for i in range(3)]),
        ui.object_3d(target, mesh=ui.glb("target_frame.glb"), orientation="absolute"),
        # low on the screen: macOS stops drawing a window that others cover completely, and then
        # the captured frames are black
        ui.window(screen=0, rect=RECT),
        coordinate=ui.coordinate(frame="ECEF"),
        environment=ui.environment(
            # fixed sun from behind the camera, so both runs are lit the same
            sun=ui.sun(direction=tuple(float(x) for x in (cam / np.linalg.norm(cam) + 0.5 * up)),
                       illuminance=100000.0, shadows=False),
            ambient=0.3, earth=ui.earth()),
        theme=ui.theme(mode="dark", scheme="default"),
    )


if __name__ == "__main__":
    open(sys.argv[1], "w").write(build().emit_kdl())
