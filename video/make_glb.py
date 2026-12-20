"""Write cubesat_wheels.glb (an open 3U CubeSat frame with three reaction wheels) and
target_frame.glb (a thin frame that marks the target attitude) into a folder.

    python video/make_glb.py <folder>

Same idea as the drone example's model: every spinning part is its own named node whose origin is
on its axis (Wheel_1, Wheel_2, Wheel_3), so the schematic can turn it with ui.joint(). The wheels
are drawn much larger than the real ones so their motion can be seen; only the frame is to scale
(1 unit = 10 cm, 1U). The parts are built with the long axis on y, then written in body axes
(long axis z), which is what object_3d(orientation="absolute") expects.
"""
import json
import os
import struct
import sys

import numpy as np


def box(c, s):
    c, s = np.array(c, float), np.array(s, float) / 2
    pos, nor, idx = [], [], []
    for ax in range(3):
        for sg in (-1, 1):
            n = np.zeros(3)
            n[ax] = sg
            u, v = np.eye(3)[(ax + 1) % 3], np.eye(3)[(ax + 2) % 3]
            b = len(pos)
            for a, d in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                pos.append(c + s * (n + a * u + d * v))
                nor.append(n)
            q = [0, 1, 2, 0, 2, 3] if sg > 0 else [0, 2, 1, 0, 3, 2]
            idx += [b + i for i in q]
    return np.array(pos), np.array(nor), np.array(idx)


def ring(r0, r1, h, n=64, a0=0.0, a1=2 * np.pi):
    """Annulus sector about +Y, centred on the origin."""
    pos, nor, idx = [], [], []

    def quad(p, nn):
        b = len(pos)
        pos.extend(p)
        nor.extend(nn)
        m = np.cross(p[1] - p[0], p[2] - p[0])
        q = [0, 1, 2, 0, 2, 3] if m @ (nn[0] + nn[2]) > 0 else [0, 2, 1, 0, 3, 2]
        idx.extend(b + i for i in q)

    th = np.linspace(a0, a1, n + 1)
    up = np.array([0, 1.0, 0])
    for a, b in zip(th[:-1], th[1:]):
        da, db = np.array([np.cos(a), 0, np.sin(a)]), np.array([np.cos(b), 0, np.sin(b)])
        for s in (1, -1):
            quad([r0 * da + s * h / 2 * up, r1 * da + s * h / 2 * up,
                  r1 * db + s * h / 2 * up, r0 * db + s * h / 2 * up], [s * up] * 4)
        quad([r1 * da - h / 2 * up, r1 * da + h / 2 * up, r1 * db + h / 2 * up, r1 * db - h / 2 * up],
             [da, da, db, db])
        if r0 > 0:
            quad([r0 * da - h / 2 * up, r0 * da + h / 2 * up, r0 * db + h / 2 * up, r0 * db - h / 2 * up],
                 [-da, -da, -db, -db])
    return np.array(pos), np.array(nor), np.array(idx)


def rot(m, R):
    return m[0] @ R.T, m[1] @ R.T, m[2]


def join(ms):
    p, n, i, b = [], [], [], 0
    for m in ms:
        p.append(m[0])
        n.append(m[1])
        i.append(m[2] + b)
        b += len(m[0])
    return np.concatenate(p), np.concatenate(n), np.concatenate(i)


def mat(name, rgb, metal=0.2, rough=0.5, emit=0.0):
    # sRGB colour -> the linear values glTF wants
    lin = [float((c / 255) ** 2.2) for c in rgb]
    return {"name": name, "pbrMetallicRoughness": {"baseColorFactor": lin + [1.0],
            "metallicFactor": metal, "roughnessFactor": rough}, "emissiveFactor": [emit * c for c in lin]}


MATS = [mat("frame", (150, 158, 170), 0.3, 0.5, 0.1), mat("panel", (28, 46, 92), 0.1, 0.5, 0.35),
        mat("disc", (70, 78, 92), 0.2, 0.6, 0.35), mat("mark", (250, 250, 250), 0.0, 0.8, 0.4),
        mat("w1", (255, 110, 90), 0.0, 0.7, 0.25), mat("w2", (90, 220, 130), 0.0, 0.7, 0.25),
        mat("w3", (90, 160, 255), 0.0, 0.7, 0.25), mat("target", (255, 210, 60), 0.0, 1.0, 0.5),
        mat("t1", (255, 110, 90), 0.0, 1.0, 1.2), mat("t2", (90, 220, 130), 0.0, 1.0, 1.2),
        mat("t3", (90, 160, 255), 0.0, 1.0, 1.2)]

TO_BODY = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # build axes -> body axes
ROD_ARM = 100.0
L = 3.405  # 3U length in units of 10 cm, along build axis y = body z
E = 0.06


def frame(half, e, ys, length):
    out = [box((sx * half, 0, sz * half), (e, length, e)) for sx in (-1, 1) for sz in (-1, 1)]
    for y in ys:
        out += [box((0, y, s * half), (2 * half, e, e)) for s in (-1, 1)]
        out += [box((s * half, y, 0), (e, e, 2 * half)) for s in (-1, 1)]
    return out


rails = frame(.5, E, (-L / 2, -L / 6, L / 6, L / 2), L)
# solar panel on the far side only, so the wheels stay visible; boresight marker on +z
panels = [box((-.53, 0, 0), (.02, L - .1, .9))]
parts = [("Body", None, [(0, join(rails)), (1, join(panels))])]

# wheel axes body x, y, z in build axes are x, -z, y; R turns the ring's +Y onto the axis
AXES = [np.array([1.0, 0, 0]), np.array([0, 0, -1.0]), np.array([0, 1.0, 0])]
POS = [(0.0, L / 3, 0.0), (0.0, 0.0, 0.0), (0.0, -L / 3, 0.0)]
for k, (ax, p) in enumerate(zip(AXES, POS)):
    y = np.array([0, 1.0, 0])
    if np.allclose(ax, y):
        R = np.eye(3)
    else:
        v = np.cross(y, ax)
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + K + K @ K
    r = 0.42
    disc = join([ring(0.06, r * .8, .10), ring(0, .06, .9, 24)])
    rim = ring(r * .8, r, .18)
    marks = join([ring(0.10, r * .8, .13, 10, 0.0, 0.5), ring(r * .78, r * 1.015, .20, 10, 0.0, 0.5)])
    parts.append((f"Wheel_{k + 1}", p, [(2, rot(disc, R)), (4 + k, rot(rim, R)), (3, rot(marks, R))]))
    # Torque rod: sits inside the shaft and slides out along the wheel axis with the torque. Joints
    # can only rotate, so the node turns by a tiny angle about a pivot ROD_ARM away (0.35 deg = 0.6).
    side = TO_BODY.T @ np.roll(np.eye(3)[k], -1)  # body z, x, y for wheels x, y, z
    rod = rot(ring(0, .05, .86, 24), R)
    parts.append((f"Torque_{k + 1}", tuple(np.array(p) - ROD_ARM * side),
                  [(8 + k, (rod[0] + ROD_ARM * side, rod[1], rod[2]))]))

# target: thin frame, a little larger, with a tip on +z so the two ends differ
G = L + .5
target = [("Target", None, [(7, join(frame(.62, .025, (-G / 2, G / 2), G)
                                     + [box((0, G / 2 + .12, 0), (.12, .24, .12))]))])]


def write(path, parts):
    blob, views, accs, meshes, nodes = b"", [], [], [], []

    def add(a, target, typ, ct):
        nonlocal blob
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes, "target": target})
        acc = {"bufferView": len(views) - 1, "componentType": ct, "count": len(a), "type": typ}
        if typ == "VEC3":
            acc.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        accs.append(acc)
        blob += a.tobytes()
        return len(accs) - 1

    for name, t, prims in parts:
        ps = []
        for m, (p, n, i) in prims:
            p, n = p @ TO_BODY.T, n @ TO_BODY.T
            ps.append({"attributes": {"POSITION": add(p.astype("<f4"), 34962, "VEC3", 5126),
                                      "NORMAL": add(n.astype("<f4"), 34962, "VEC3", 5126)},
                       "indices": add(i.astype("<u4"), 34963, "SCALAR", 5125), "material": m})
        meshes.append({"name": name, "primitives": ps})
        nodes.append({"name": name, "mesh": len(meshes) - 1, **({"translation": (TO_BODY @ t).tolist()} if t else {})})
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
           "nodes": nodes, "meshes": meshes, "materials": MATS, "accessors": accs, "bufferViews": views,
           "buffers": [{"byteLength": len(blob)}]}
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(blob)))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


write(os.path.join(sys.argv[1], "cubesat_wheels.glb"), parts)
write(os.path.join(sys.argv[1], "target_frame.glb"), target)
