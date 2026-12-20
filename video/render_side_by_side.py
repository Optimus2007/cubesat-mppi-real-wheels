"""Render the slow-motion LQR vs MPPI video from the recorded runs (video/record_runs.py).

    python video/render_side_by_side.py capture <work>   # editor frames, opens editor windows
    python video/render_side_by_side.py encode  <work>   # overlay, media/*.mp4 and *.gif
    python video/render_side_by_side.py still   <work> 0 300 900   # single frames, for checking

The 3D views are screenshots of the Elodin editor itself, taken at exact recording times with its
built-in ELODIN_SCREENSHOT_SEQUENCE capture, so playback speed is just the spacing of those times.
Needs the Elodin editor ($ELODIN_BIN, default "elodin" on PATH) and ffmpeg ($FFMPEG).
"""
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "sim"))
import params as P  # noqa: E402

FPS = 30
W, H = 1280, 720
VIEW_Y, VIEW_H = 46, 482
COL = [(255, 110, 90), (90, 220, 130), (90, 160, 255)]
BG, FG, DIM, RED, GRN, YEL = (14, 16, 20), (238, 240, 244), (150, 156, 168), (255, 92, 92), (96, 220, 140), (255, 210, 60)
SLEW_T = 10.0
CTRL = ("lqr", "mppi")

# case, sim time from/to [s], playback speed, wheel spin scale in the 3D view, chart, caption
SEGMENTS = [
    ("title", 2.5, "slew", 9.5),
    ("slew", 9.5, 27.4, 4, 0.01, "err", "90° slew from rest, physics at 1000 Hz"),
    ("slew", 27.4, 28.2, 0.1, 1.0, "err", "MPPI reaches the 2° accuracy limit; LQR has overshot"),
    ("slew", 28.2, 60.0, 6, 0.01, "err", "LQR swings back and settles later, but steadier"),
    ("slew", 60.0, 60.8, 0.1, 1.0, "jit", "Holding the target"),
    ("slew", 60.8, 180.0, 30, 0.01, "jit", "Holding the target: MPPI's aim keeps wandering"),
    ("card", 3.5, "slew", 180.0),
    ("title", 2.5, "stuck", 9.9),
    ("stuck", 9.9, 10.5, 0.1, 0.1, "err", "Slew command at 10 s: LQR's x wheel command is refused, torque drops to 0"),
    ("stuck", 10.5, 60.0, 9, 0.005, "err", "MPPI turns to the target; LQR stays stuck"),
    ("card", 4.5, "stuck", 60.0),
]


def timeline():
    """One entry per video frame: (kind, case, sim time, speed, spin, chart, caption)."""
    out = []
    for s in SEGMENTS:
        if s[0] in ("title", "card"):
            near = next(x for x in SEGMENTS if x[0] == s[2] and x[1 if s[0] == "title" else 2] == s[3])
            out += [(s[0], s[2], s[3], near[3], near[4], near[5], "")] * round(s[1] * FPS)
            continue
        case, t0, t1, speed, spin, chart, cap = s
        n = round((t1 - t0) / speed * FPS)
        out += [("run", case, round(t0 + i * speed / FPS, 6), speed, spin, chart, cap) for i in range(n)]
    # a title/card reuses the frame next to it; clamp to the recorded range
    return [(k, c, min(t, 179.95), v, sp, ch, cap) for k, c, t, v, sp, ch, cap in out]


def shot_path(work, case, ctrl, spin, t):
    return os.path.join(work, "frames", f"{case}_{ctrl}_{spin}", f"{round(t * 1e6):010d}.png")


# ------------------------------------------------------------------ capture
def capture_group(work, case, ctrl, spin, times, port, rect):
    """Editor screenshots for one run and one spin scale. Frames the OS did not draw (window fully
    covered by others) come out black; those and frames with an editor tooltip are taken again."""
    d = os.path.dirname(shot_path(work, case, ctrl, spin, 0))
    raw = os.path.join(d, "raw")
    os.makedirs(raw, exist_ok=True)
    kdl = os.path.join(d, "view.kdl")
    subprocess.run([sys.executable, os.path.join(HERE, "editor_view.py"), kdl], check=True,
                   env={**os.environ, "VIDEO_SPIN_SCALE": str(spin), "VIDEO_RECT": rect,
                        "PYTHONDONTWRITEBYTECODE": "1"})
    for attempt in range(6):
        for f in os.listdir(raw):
            os.remove(os.path.join(raw, f))
        todo = [t for t in times if not os.path.exists(shot_path(work, case, ctrl, spin, t))]
        if not todo:
            break
        seq = os.path.join(d, "seq.json")
        caps = [{"time_s": t, "path": os.path.join(raw, f"{round(t * 1e6):010d}.png")} for t in todo]
        json.dump({"captures": caps}, open(seq, "w"))
        env = {**os.environ, "ELODIN_SCREENSHOT_SEQUENCE": seq, "ELODIN_SCREENSHOT_EXIT": "1",
               "ELODIN_SCREENSHOT_DELAY": "7", "ELODIN_ASSETS": os.path.join(work, "assets"),
               "ELODIN_CONFIG_DIR": os.path.join(work, "cfg"), "ELODIN_CACHE_DIR": os.path.join(work, "cache"),
               "ELODIN_WINIT_MODE": "continuous",  # full frame rate without keyboard focus
               "TMPDIR": work}
        with open(os.path.join(d, "editor.log"), "w") as log:
            p = subprocess.Popen([os.environ.get("ELODIN_BIN", "elodin"), "editor",
                            os.path.join(work, f"{case}_{ctrl}.db"), "--schematic", kdl, "--addr",
                            f"127.0.0.1:{port + 2 * attempt}", "--offline"],
                                 env=env, stdout=log, stderr=log)
            black = harvest(p, caps, lambda us: shot_path(work, case, ctrl, spin, us / 1e6))
        left = sum(not os.path.exists(shot_path(work, case, ctrl, spin, t)) for t in todo)
        print(f"{case}_{ctrl} spin {spin}: {len(todo) - left} of {len(todo)} frames, {black} rejected", flush=True)
        if p.returncode and left == len(todo):
            sys.exit("the editor did not run:\n" + open(os.path.join(d, "editor.log")).read()[-600:])
    return all(os.path.exists(shot_path(work, case, ctrl, spin, t)) for t in times)


def has_tooltip(view):
    """True if an editor tooltip (mouse resting on its status bar) covers the bottom of the view.
    That area shows only blue Earth, so flat dark grey there is a tooltip."""
    a = np.asarray(view.convert("RGB"), dtype=int)[-90:]
    return ((a.max(2) < 40) & (a.max(2) - a.min(2) < 6)).sum() > 300


def harvest(p, caps, out):
    """Crop and store each screenshot as soon as the editor has moved on to the next one."""
    black, n, last = 0, 0, time.time()
    while n < len(caps):
        path = caps[n]["path"]
        done = p.poll() is not None
        if os.path.exists(path) and (done or n + 1 < len(caps) and os.path.exists(caps[n + 1]["path"])):
            im = Image.open(path).convert("RGB")
            w, h = im.size
            if np.asarray(im.resize((32, 32))).max() < 8:
                black += 1
            else:
                view = im.crop((0, 198, w, h - 238))  # drop the tab bar and timeline (2x screen)
                view = view.resize((W // 2, round(view.height * W / 2 / view.width)), Image.LANCZOS)
                y = (view.height - VIEW_H) // 2
                view = view.crop((0, y, W // 2, y + VIEW_H))
                if has_tooltip(view):
                    black += 1
                else:
                    view.save(out(int(os.path.basename(path)[:-4])))
            os.remove(path)
            n, last = n + 1, time.time()
        elif done:
            n += 1  # the editor ended without this one; the next attempt takes it
        elif time.time() - last > 60:
            p.kill()
        else:
            time.sleep(0.1)
    p.wait()
    return black


def capture(work, only=()):
    os.makedirs(os.path.join(work, "assets"), exist_ok=True)
    subprocess.run([sys.executable, os.path.join(HERE, "make_glb.py"), os.path.join(work, "assets")], check=True)
    need = {}
    for _, case, t, _, spin, _, _ in timeline():
        need.setdefault((case, spin), set()).add(t)
    # two windows next to each other, LQR and MPPI
    rects = {"lqr": "0,25,45,75", "mppi": "54,25,45,75"}

    def side(ctrl):
        ok = True
        for i, ((case, spin), ts) in enumerate(need.items()):
            if only and case not in only:
                continue
            ok &= capture_group(work, case, ctrl, spin, sorted(ts),
                                2400 + 40 * i + 20 * CTRL.index(ctrl), rects[ctrl])
        return ok

    t0 = time.time()
    with ThreadPoolExecutor(2) as ex:
        ok = all(list(ex.map(side, CTRL)))
    print(f"{time.time() - t0:.0f} s")
    if not ok:
        sys.exit("frames missing, run capture again")


# ------------------------------------------------------------------ overlay
def font(size, bold=False):
    import matplotlib
    f = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", f), size)


F = {(s, b): font(s, b) for s in (12, 13, 14, 15, 16, 18, 22, 28, 34) for b in (False, True)}


class Run:
    def __init__(self, work, case, ctrl):
        d = np.load(os.path.join(work, f"{case}_{ctrl}.npz"))
        self.t, self.err, self.evec, self.tau, self.h = (d[k] for k in ("t", "err", "evec", "tau", "h"))
        self.m = json.loads(open(os.path.join(work, f"{case}_{ctrl}.json")).read().strip().splitlines()[-1])
        self.dt = self.t[1] - self.t[0]

    def at(self, t):
        return min(len(self.t) - 1, int(round(t / self.dt)))

    def torque(self, t, span):
        """Mean applied wheel torque over the sim time one video frame covers."""
        a, b = self.at(t), self.at(t + span)
        return self.tau[a:max(a + 1, b)].mean(0)

    def p2p(self, t):
        a, b = self.at(max(0, t - P.REQ_JITTER_WINDOW_S)), self.at(t) + 1
        return float((self.evec[a:b].max(0) - self.evec[a:b].min(0)).max())


def ctrl_note(ctrl, rate):
    return (f"new command every tick ({rate:.0f} Hz)" if ctrl == "lqr"
            else "replans every 100 ms, holds its command between")


def panel(img, d, x0, run, ctrl, t, speed, chart):
    """Everything below and on top of one 3D view."""
    i = run.at(t)
    err = run.err[i]
    d.rectangle([x0, 0, x0 + W // 2 - 1, VIEW_Y - 1], fill=BG)
    d.text((x0 + 14, 8), ctrl.upper(), font=F[28, True], fill=FG)
    d.text((x0 + 14 + d.textlength(ctrl.upper(), font=F[28, True]) + 12, 18),
           ctrl_note(ctrl, run.m["rate_hz"]), font=F[14, False], fill=DIM)
    # error box, covers the editor's view cube
    d.rectangle([x0 + 474, VIEW_Y, x0 + W // 2 - 1, VIEW_Y + 168], fill=BG)
    d.text((x0 + 486, VIEW_Y + 10), "pointing error", font=F[14, False], fill=DIM)
    d.text((x0 + 486, VIEW_Y + 30), f"{err:.2f}°", font=F[34, True],
           fill=GRN if err <= P.REQ_ACCURACY_DEG else RED)
    d.text((x0 + 486, VIEW_Y + 74), f"limit {P.REQ_ACCURACY_DEG:.0f}°", font=F[14, False], fill=DIM)
    d.text((x0 + 486, VIEW_Y + 100), "simulated time", font=F[14, False], fill=DIM)
    d.text((x0 + 486, VIEW_Y + 120), f"{t:.2f} s" if speed >= 1 else f"{t:.3f} s", font=F[22, True], fill=FG)

    y = VIEW_Y + VIEW_H
    d.rectangle([x0, y, x0 + W // 2 - 1, H], fill=BG)
    # wheel torque bars
    d.text((x0 + 14, y + 12), "wheel torque / limit", font=F[13, False], fill=DIM)
    tau = run.torque(t, speed / FPS) / P.TAU_MAX
    cx, half = x0 + 112, 72
    for k in range(3):
        by = y + 42 + 34 * k
        d.text((x0 + 14, by - 1), "xyz"[k], font=F[15, True], fill=COL[k])
        d.rectangle([cx - half, by, cx + half, by + 16], outline=(70, 76, 88))
        v = float(np.clip(tau[k], -1, 1))
        d.rectangle(sorted([cx, cx + v * half])[:1] + [by + 1] + sorted([cx, cx + v * half])[1:] + [by + 15],
                    fill=COL[k])
        d.line([cx, by - 2, cx, by + 18], fill=FG)
        lim = abs(v) >= 0.995
        d.text((cx + half + 10, by - 1), f"{v:+.2f}", font=F[14, lim], fill=RED if lim else FG)
        d.text((cx + half + 10, by + 15), "LIMIT" if lim else "", font=F[12, True], fill=RED)
    d.text((x0 + 14, y + 148), "limit ±1.0 mNm", font=F[12, False], fill=DIM)

    # chart
    gx, gy, gw, gh = x0 + 310, y + 36, 316, 122
    d.rectangle([gx, gy, gx + gw, gy + gh], outline=(70, 76, 88))
    n = gw
    if chart == "err":
        a, b, lo, hi = 5.0, 60.0, 0.0, 95.0
        d.text((gx, y + 12), "pointing error, °", font=F[13, False], fill=DIM)
        ts = np.linspace(a, b, n)
        ys = np.where(ts <= t, run.err[[run.at(v) for v in ts]], np.nan)[:, None]
        cols = [FG]
        refs = [(P.REQ_ACCURACY_DEG, YEL)]
        ticks = (90, 45, 0)
    else:
        a, b, lo, hi = t - P.REQ_JITTER_WINDOW_S, t, -0.75, 0.75
        p = run.p2p(t)
        bad = p > P.REQ_JITTER_DEG
        d.text((gx - 32, y + 12), "axis errors, last 10 s:", font=F[13, False], fill=DIM)
        d.text((gx + 130, y + 10), f"moved {p:.2f}°", font=F[15, True], fill=RED if bad else GRN)
        d.text((gx + gw, y + 13), f"limit {P.REQ_JITTER_DEG}°", font=F[12, False], fill=DIM, anchor="ra")
        ts = np.linspace(a, b, n)
        ys = run.evec[[run.at(v) for v in ts]]
        cols, refs, ticks = COL, [], (0.5, 0, -0.5)
    Y = lambda v: gy + gh - (np.clip(v, lo, hi) - lo) / (hi - lo) * gh  # noqa: E731
    for tk in ticks:
        d.line([gx, Y(tk), gx + gw, Y(tk)], fill=(40, 45, 54))
        d.text((gx - 6, Y(tk)), f"{tk:g}", font=F[12, False], fill=DIM, anchor="rm")
    for v, c in refs:
        d.line([gx, Y(v), gx + gw, Y(v)], fill=c)
    for k, c in enumerate(cols):
        pts = [(gx + m, float(Y(v))) for m, v in enumerate(ys[:, k]) if np.isfinite(v)]
        if len(pts) > 1:
            d.line(pts, fill=c, width=2)
            d.ellipse([pts[-1][0] - 3, pts[-1][1] - 3, pts[-1][0] + 3, pts[-1][1] + 3], fill=c)
    if chart == "err":
        d.text((gx, gy + gh + 4), "5 s", font=F[12, False], fill=DIM)
        d.text((gx + gw, gy + gh + 4), "60 s", font=F[12, False], fill=DIM, anchor="ra")


def centered(d, y, s, f, fill=FG):
    d.text((W // 2, y), s, font=f, fill=fill, anchor="ma")


def speed_label(v):
    return f"{v:g}x" + (" slow motion" if v < 1 else " speed")


def spin_label(s):
    return "wheels turn at true speed" if s == 1 else f"wheel spin drawn at 1/{round(1 / s)}"


def verdict(m):
    acc = "reaches 2° accuracy" if m["meets_accuracy"] else f"ends {m['ss_max_deg']:.0f}° off target"
    if not m["meets_accuracy"]:
        return acc, "FAILS", RED
    jit = f"moves up to {m['jitter_p2p_deg']:.2f}° per 10 s (max {P.REQ_JITTER_DEG}°)"
    return f"{acc}, {jit}", "PASSES" if m["meets_req"] else "FAILS ON JITTER", GRN if m["meets_req"] else RED


def compose(work, runs, frame):
    kind, case, t, speed, spin, chart, cap = frame
    img = Image.new("RGB", (W, H), BG)
    for c, ctrl in enumerate(CTRL):
        img.paste(Image.open(shot_path(work, case, ctrl, spin, t)), (c * W // 2, VIEW_Y))
    if kind != "run":
        return card(img, kind, case, runs)
    d = ImageDraw.Draw(img)
    for c, ctrl in enumerate(CTRL):
        panel(img, d, c * W // 2, runs[case, ctrl], ctrl, t, speed, chart)
    d.line([W // 2, 0, W // 2, H], fill=(70, 76, 88), width=2)
    slow = speed < 1
    s = speed_label(speed)
    w = d.textlength(s, font=F[18, True])
    d.rectangle([10, VIEW_Y + 10, 26 + w, VIEW_Y + 40], fill=YEL if slow else (50, 56, 68))
    d.text((18, VIEW_Y + 14), s, font=F[18, True], fill=(20, 20, 20) if slow else FG)
    d.text((12, VIEW_Y + 48), spin_label(spin), font=F[13, False], fill=FG)
    w = d.textlength(cap, font=F[16, True])
    y = VIEW_Y + VIEW_H - 34
    d.rectangle([W // 2 - w / 2 - 12, y, W // 2 + w / 2 + 12, y + 28], fill=BG)
    centered(d, y + 4, cap, F[16, True])
    d.text((12, VIEW_Y + VIEW_H - 24), "yellow frame = target", font=F[13, False], fill=YEL)
    return img


def card(img, kind, case, runs):
    """Title and result cards: text over the dimmed 3D views."""
    img = Image.blend(img, Image.new("RGB", (W, H), BG), 0.82)
    d = ImageDraw.Draw(img)
    for x0 in (0, W // 2):  # hide the editor's view cube
        d.rectangle([x0 + 474, VIEW_Y, x0 + W // 2 - 1, VIEW_Y + 168], fill=BG)
    if kind == "title" and case == "slew":
        centered(d, 190, "LQR vs MPPI on the same 90° CubeSat slew", F[34, True])
        for k, s in enumerate(["Elodin cube-sat example, CubeWheel Medium wheels (1.0 mNm, 10.8 mNms), 3U body",
                               "MinXSS requirement: 2° accuracy, at most 0.3° of movement per 10 s",
                               "physics at 1000 Hz · LQR runs every tick · MPPI replans every 100 ms and holds in between",
                               "one MPPI plan takes 4.57 ms (Rust, one thread, Apple M2 laptop, not flight hardware)"]):
            centered(d, 270 + 36 * k, s, F[18, False], FG if k < 3 else DIM)
        centered(d, 450, "rods on the wheels = torque · white mark = wheel angle · wheels drawn oversized",
                 F[16, False], YEL)
    elif kind == "title":
        centered(d, 210, "Same slew size, wheels already at 75 % of capacity", F[34, True])
        centered(d, 290, "physics at 120 Hz, the example's own rate, with its original momentum cutoff", F[18, False])
        centered(d, 326, "The cutoff checks LQR's command before clipping it to the wheel's torque limit", F[18, False])
    else:
        centered(d, 150, "Result of this slew (last 30 s of a 180 s run)", F[28, True])
        for k, ctrl in enumerate(CTRL):
            s, v, col = verdict(runs[case, ctrl].m)
            centered(d, 215 + 92 * k, f"{ctrl.upper()}  {v}", F[28, True], col)
            centered(d, 255 + 92 * k, s, F[18, False])
        tot = json.load(open(os.path.join(ROOT, "results", "summary_1000hz.json")))
        if case == "slew":
            b = tot["b"]
            centered(d, 430, f"All 8 slews at 1000 Hz: LQR meets the requirement {b['lqr']['meets_requirement']}/8, "
                             f"MPPI {b['mppi']['meets_requirement']}/8", F[18, True])
        else:
            c = tot["c"]
            centered(d, 430, "Why LQR sticks: the cutoff tests command x time step, before clipping to the limit.", F[18, True])
            centered(d, 464, f"At 1000 Hz LQR passes {c['lqr']['meets_requirement']}/8 of these slews, "
                             f"MPPI {c['mppi']['meets_requirement']}/8 (jitter).", F[18, True])
    return img


def load_runs(work):
    return {(c, k): Run(work, c, k) for c in ("slew", "stuck") for k in CTRL}


def ffmpeg():
    return os.environ.get("FFMPEG") or shutil.which("ffmpeg") or sys.exit("ffmpeg not found, set $FFMPEG")


def encode(work):
    runs, frames = load_runs(work), timeline()
    out = os.path.join(ROOT, "media")
    os.makedirs(out, exist_ok=True)
    comp = os.path.join(work, "comp")
    shutil.rmtree(comp, ignore_errors=True)
    os.makedirs(comp)

    def one(i):
        compose(work, runs, frames[i]).save(os.path.join(comp, f"{i:05d}.png"), compress_level=1)

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, range(len(frames))))
    src = ["-framerate", str(FPS), "-i", os.path.join(comp, "%05d.png")]
    mp4 = os.path.join(out, "lqr_vs_mppi_slow_motion.mp4")
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", *src, "-c:v", "libx264", "-preset", "slow", "-crf", "20",
                    "-maxrate", "1400k", "-bufsize", "4M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4],
                   check=True)
    # GIF: the hold phase of the slew, 0.1x then 30x
    a = next(i for i, f in enumerate(frames) if f[0] == "run" and f[5] == "jit")
    gif = os.path.join(out, "lqr_vs_mppi_slow_motion.gif")
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-ss", str((a + 90) / FPS), "-t", "8.9", *src, "-vf",
                    "fps=10,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];"
                    "[b][p]paletteuse=dither=none:diff_mode=rectangle", gif], check=True)
    print(f"{len(frames)} frames, {len(frames) / FPS:.1f} s")
    for f in (mp4, gif):
        print(f, f"{os.path.getsize(f) / 1e6:.2f} MB")


if __name__ == "__main__":
    cmd, work = sys.argv[1], os.path.realpath(sys.argv[2])
    if cmd == "capture":
        capture(work, sys.argv[3:])
    elif cmd == "encode":
        encode(work)
    else:
        runs, frames = load_runs(work), timeline()
        for i in map(int, sys.argv[3:]):
            compose(work, runs, frames[i]).save(os.path.join(work, f"still_{i}.png"))
            print(i, frames[i])
