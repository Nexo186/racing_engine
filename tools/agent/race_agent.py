#!/usr/bin/env python3
"""Agent pipeline for racing_engine (ZENITH R).

Plays the real, full game window (wgpu/Vulkan renderer + HUD + physics + audio
mixer), never the headless `--sim` mode, and gives an agent two observation
channels plus one action channel:

  * in-window vision : live PNG / raw RGB frames of the game's client area,
                       captured from the window itself by a background thread at
                       15-20 Hz (stream / autopilot), written atomically to
                       vision/latest.png, vision/frame.raw and vision/vision.json
                       so agents can poll real-time vision with ~50 ms latency.
  * state telemetry  : live JSON written by the game every frame when
                       RACE_AGENT_TELEMETRY is set (position, forward vector,
                       speed, gear, rpm, lap/lap_time/best, surface, slip).
  * input            : real keyboard events (key down / hold / up) sent to the
                       game window, exactly like a human at the keyboard.

The pipeline also ships a closed-loop driver (autopilot) that follows the oval
centerline using only those channels: telemetry for control, screen shots for
review. It is the reference player for QA runs.

Commands (run with `py tools/agent/race_agent.py <cmd> ...`):
  start   [--run-dir DIR]            launch the full game window with telemetry
  stop                               stop the game launched by `start`
  state                              print the latest telemetry JSON
  see     [--out FILE]               capture the game window to PNG (single frame)
  vision  [--out FILE] [--raw]        capture one latest-frame PNG / raw RGB
  stream  [--fps N] [--seconds N]    run real-time vision (vision/latest.png + vision.json)
  hold    KEYS MS                    hold keys (e.g. W+D) for MS milliseconds
  act     STEPS                      scripted input, e.g. "W:1500,W+A:900,S:300"
  autopilot [--laps N] [...]         drive the real game for N full laps (live vision on)
"""
import argparse
import ctypes
import json
import math
import os
import struct
import shutil
import subprocess
import sys
import threading
import time
import zlib
from ctypes import wintypes

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
EXE = os.path.join(ROOT, "target", "release", "racing_engine.exe")
TITLE_MATCH = "ZENITH R - Racing Engine"
RUNS_DIR = os.path.join(ROOT, "tools", "agent", "runs")

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

VK = {
    "W": 0x57, "A": 0x41, "S": 0x53, "D": 0x44, "R": 0x52, "C": 0x43, "G": 0x47, "H": 0x48,
    "1": 0x31, "2": 0x32, "3": 0x33, "4": 0x34, "5": 0x35, "6": 0x36,
    "SPACE": 0x20, "ESC": 0x1B, "UP": 0x26, "DOWN": 0x28, "LEFT": 0x25, "RIGHT": 0x27,
}


# --------------------------------------------------------------------------- window
def find_window():
    """Return (hwnd, pid, title) of the game window, or None."""
    found = []
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            buf = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(hwnd, buf, 256)
            if TITLE_MATCH in buf.value:
                pid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                found.append((hwnd, pid.value, buf.value))
        return True

    user32.EnumWindows(proc(cb), 0)
    return found[0] if found else None


def require_window():
    win = find_window()
    if not win:
        sys.exit("Game window not found. Run `race_agent.py start` first.")
    return win


def focus(hwnd):
    """Bring the game window to the foreground so keyboard events reach it."""
    if user32.GetForegroundWindow() == hwnd:
        return True
    user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    fg = user32.GetForegroundWindow()
    cur = kernel32.GetCurrentThreadId()
    fg_tid = user32.GetWindowThreadProcessId(fg, None)
    user32.AttachThreadInput(cur, fg_tid, True)
    user32.BringWindowToTop(hwnd)
    user32.SetForegroundWindow(hwnd)
    user32.AttachThreadInput(cur, fg_tid, False)
    time.sleep(0.03)
    return user32.GetForegroundWindow() == hwnd


# --------------------------------------------------------------------------- input
def key_event(name, down):
    vk = VK[name.upper()]
    scan = user32.MapVirtualKeyW(vk, 0)
    user32.keybd_event(vk, scan, 0 if down else 2, 0)


class Keyboard:
    """Tracks held keys so only real state changes are sent."""

    def __init__(self):
        self.held = set()

    def set_keys(self, want):
        want = {k.upper() for k in want}
        for k in self.held - want:
            key_event(k, False)
        for k in want - self.held:
            key_event(k, True)
        self.held = want

    def tap(self, name, ms=70, hold=None):
        for k in (hold or []):
            key_event(k, True)
        key_event(name, True)
        time.sleep(ms / 1000.0)
        key_event(name, False)
        for k in (hold or []):
            key_event(k, False)


def parse_keys(text):
    return [k.strip().upper() for k in text.split("+") if k.strip()]


# --------------------------------------------------------------------------- vision
class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


def _png_chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _write_png(path, width, height, rows):
    raw = b"".join(b"\x00" + r for r in rows)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(raw, 6))
        + _png_chunk(b"IEND", b"")
    )
    with open(path, "wb") as f:
        f.write(png)


def grab_rgb(hwnd):
    """Capture the game's client area as raw RGB24 bytes. Returns (w, h, rgb)."""
    rc = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rc))
    w, h = rc.right - rc.left, rc.bottom - rc.top
    if w <= 0 or h <= 0:
        raise RuntimeError("game window has no client area (minimized?)")
    origin = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(origin))
    screen = user32.GetDC(0)
    mem = gdi32.CreateCompatibleDC(screen)
    bmp = gdi32.CreateCompatibleBitmap(screen, w, h)
    old = gdi32.SelectObject(mem, bmp)
    try:
        SRCCOPY, CAPTUREBLT = 0x00CC0020, 0x40000000
        if not gdi32.BitBlt(mem, 0, 0, w, h, screen, origin.x, origin.y, SRCCOPY | CAPTUREBLT):
            raise RuntimeError("BitBlt failed for the game window")
        bi = BITMAPINFOHEADER()
        bi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bi.biWidth, bi.biHeight, bi.biPlanes, bi.biBitCount, bi.biCompression = w, -h, 1, 32, 0
        buf = ctypes.create_string_buffer(w * h * 4)
        gdi32.GetDIBits(mem, bmp, 0, h, buf, ctypes.byref(bi), 0)
    finally:
        gdi32.SelectObject(mem, old)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem)
        user32.ReleaseDC(0, screen)
    data = buf.raw
    rgb = bytearray(w * h * 3)
    rgb[0::3] = data[2::4]
    rgb[1::3] = data[1::4]
    rgb[2::3] = data[0::4]
    return w, h, bytes(rgb)


def scale_rgb(rgb, w, h, scale):
    if scale >= 0.999:
        return rgb, w, h
    nw, nh = max(2, int(w * scale)), max(2, int(h * scale))
    if HAS_PIL:
        im = Image.frombytes("RGB", (w, h), rgb).resize((nw, nh), Image.Resampling.BOX)
        return im.tobytes(), nw, nh
    out = bytearray(nw * nh * 3)
    xs = [min(w - 1, int(i / scale)) for i in range(nw)]
    ys = [min(h - 1, int(j / scale)) for j in range(nh)]
    for j, sy in enumerate(ys):
        src, dst = sy * w * 3, j * nw * 3
        for i, sx in enumerate(xs):
            o, d = src + sx * 3, dst + i * 3
            out[d:d + 3] = rgb[o:o + 3]
    return bytes(out), nw, nh


def save_png(rgb, w, h, path, compress_level=0):
    """Fast PNG writer (PIL when available), atomically replacing `path`."""
    tmp = path + ".tmp"
    if HAS_PIL:
        Image.frombytes("RGB", (w, h), rgb).save(tmp, format="PNG", compress_level=compress_level)
    else:
        _write_png(tmp, w, h, [rgb[y * w * 3:(y + 1) * w * 3] for y in range(h)])
    os.replace(tmp, path)


def grab_window(hwnd, path, focus_first=True, scale=1.0):
    """Capture the game's client area (in-window vision) and save it as PNG."""
    if focus_first:
        focus(hwnd)
        time.sleep(0.03)
    w, h, rgb = grab_rgb(hwnd)
    rgb, vw, vh = scale_rgb(rgb, w, h, scale)
    save_png(rgb, vw, vh, path)
    return vw, vh


class VisionStream:
    """Background real-time vision channel: latest PNG + raw RGB + JSON header."""

    def __init__(self, hwnd, out_dir, fps=15.0, scale=0.5, focus_window=True):
        self.hwnd = hwnd
        self.out_dir = out_dir
        self.fps = max(1.0, float(fps))
        self.scale = scale
        self.focus_window = focus_window
        self.frame = 0
        self.measured_fps = 0.0
        self.last_error = None
        self.stop_event = threading.Event()
        os.makedirs(out_dir, exist_ok=True)
        self.thread = threading.Thread(target=self._run, name="race-vision", daemon=True)

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=2.0)

    def _atomic_write(self, path, data):
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)

    def _run(self):
        period = 1.0 / self.fps
        fps_t0, fps_n = time.time(), 0
        while not self.stop_event.is_set():
            t0 = time.time()
            try:
                if self.focus_window and user32.GetForegroundWindow() != self.hwnd:
                    focus(self.hwnd)
                w, h, rgb = grab_rgb(self.hwnd)
                rgb, vw, vh = scale_rgb(rgb, w, h, self.scale)
                self.frame += 1
                fps_n += 1
                self._atomic_write(os.path.join(self.out_dir, "frame.raw"), rgb)
                save_png(rgb, vw, vh, os.path.join(self.out_dir, "latest.png"))
                header = {
                    "frame": self.frame, "t": round(t0, 3), "w": vw, "h": vh,
                    "src_w": w, "src_h": h, "fps": round(self.measured_fps, 1),
                    "capture_ms": round((time.time() - t0) * 1000.0, 1),
                    "png": os.path.join(self.out_dir, "latest.png"),
                    "raw": os.path.join(self.out_dir, "frame.raw"),
                }
                self._atomic_write(
                    os.path.join(self.out_dir, "vision.json"),
                    (json.dumps(header) + "\n").encode("utf-8"),
                )
                self.last_error = None
            except Exception as exc:
                self.last_error = str(exc)
            dt = time.time() - t0
            if time.time() - fps_t0 >= 1.0:
                self.measured_fps = fps_n / (time.time() - fps_t0)
                fps_t0, fps_n = time.time(), 0
            sleep = period - dt
            if sleep > 0:
                self.stop_event.wait(sleep)


# --------------------------------------------------------------------------- game process
def latest_run_dir():
    if not os.path.isdir(RUNS_DIR):
        return None
    runs = sorted(os.listdir(RUNS_DIR))
    return os.path.join(RUNS_DIR, runs[-1]) if runs else None


def telemetry_path(run_dir=None):
    if os.environ.get("RACE_AGENT_TELEMETRY"):
        return os.environ["RACE_AGENT_TELEMETRY"]
    rd = run_dir or latest_run_dir() or os.path.join(RUNS_DIR, "manual")
    return os.path.join(rd, "telemetry.json")


def read_state(path, retries=30, delay=0.008):
    for _ in range(retries):
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read()
            if raw.strip():
                return json.loads(raw)
        except (OSError, ValueError):
            pass
        time.sleep(delay)
    return None


def cmd_start(args):
    if not os.path.isfile(EXE):
        sys.exit(f"missing {EXE}; run `cargo build --release` in {ROOT} first")
    if find_window():
        sys.exit("Game window is already open. Run `stop` first or use the other commands.")
    run_dir = args.run_dir or os.path.join(RUNS_DIR, time.strftime("%Y%m%d-%H%M%S"))
    shots = os.path.join(run_dir, "shots")
    os.makedirs(shots, exist_ok=True)
    env = dict(os.environ)
    env["RACE_AGENT_TELEMETRY"] = os.path.join(run_dir, "telemetry.json")
    log = open(os.path.join(run_dir, "game.log"), "w", encoding="utf-8", errors="replace")
    cmd = [EXE] + (["--car", args.car] if getattr(args, "car", "") else [])
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    with open(os.path.join(run_dir, "pid.txt"), "w") as f:
        f.write(str(proc.pid))
    deadline = time.time() + 20
    win = None
    while time.time() < deadline and not win:
        win = find_window()
        time.sleep(0.1)
    if not win:
        sys.exit("Game window did not appear (see game.log in the run folder).")
    while time.time() < deadline and read_state(env["RACE_AGENT_TELEMETRY"], retries=1) is None:
        time.sleep(0.1)
    print(json.dumps({"pid": proc.pid, "hwnd": win[0], "run_dir": run_dir,
                      "telemetry": env["RACE_AGENT_TELEMETRY"], "shots": shots}))


def cmd_stop(_args):
    win = find_window()
    if not win:
        print("no game window")
        return
    subprocess.run(["taskkill", "/PID", str(win[1]), "/F"], capture_output=True)
    print(f"stopped pid {win[1]}")


def cmd_state(args):
    st = read_state(telemetry_path(args.run_dir), retries=5)
    if st is None:
        sys.exit("no telemetry; is the game running and started via `race_agent.py start`?")
    print(json.dumps(st))


def vision_dir(run_dir=None):
    rd = run_dir or latest_run_dir() or os.path.join(RUNS_DIR, "manual")
    return os.environ.get("RACE_AGENT_VISION_DIR") or os.path.join(rd, "vision")


def cmd_see(args):
    hwnd, _, _ = require_window()
    rd = latest_run_dir() or os.path.join(RUNS_DIR, "manual")
    os.makedirs(os.path.join(rd, "shots"), exist_ok=True)
    out = args.out or os.path.join(rd, "shots", time.strftime("see-%H%M%S.png"))
    w, h = grab_window(hwnd, out, scale=args.scale)
    print(json.dumps({"shot": out, "width": w, "height": h}))


def cmd_vision(args):
    """Single fast capture; returns the latest live frame if a vision stream is running."""
    hwnd, _, _ = require_window()
    vd = vision_dir(args.run_dir)
    header_path = os.path.join(vd, "vision.json")
    t0 = time.time()
    if args.latest and os.path.isfile(header_path):
        hdr = json.loads(open(header_path, encoding="utf-8").read())
        age_ms = (time.time() - hdr["t"]) * 1000.0
        out = args.out or hdr["png"]
        if args.out:
            with open(hdr["png"], "rb") as f:
                data = f.read()
            with open(out, "wb") as f:
                f.write(data)
        print(json.dumps({"shot": out, "width": hdr["w"], "height": hdr["h"],
                          "frame": hdr["frame"], "age_ms": round(age_ms, 1), "live": True}))
        return
    out = args.out or os.path.join(vd, "latest.png")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    w, h = grab_window(hwnd, out, scale=args.scale)
    print(json.dumps({"shot": out, "width": w, "height": h,
                      "capture_ms": round((time.time() - t0) * 1000.0, 1), "live": False}))


def cmd_stream(args):
    """Run the continuous real-time vision channel until --seconds or Ctrl+C."""
    hwnd, _, _ = require_window()
    vd = vision_dir(args.run_dir)
    vs = VisionStream(hwnd, vd, fps=args.fps, scale=args.scale).start()
    print(json.dumps({"streaming": True, "vision_dir": vd, "target_fps": args.fps,
                      "scale": args.scale, "latest_png": os.path.join(vd, "latest.png"),
                      "raw": os.path.join(vd, "frame.raw"), "header": os.path.join(vd, "vision.json")}),
          flush=True)
    try:
        end = time.time() + args.seconds if args.seconds > 0 else None
        last_report = 0.0
        while end is None or time.time() < end:
            if vs.last_error:
                print(json.dumps({"error": vs.last_error}), flush=True)
                vs.last_error = None
            now = time.time()
            if now - last_report >= 1.0:
                last_report = now
                print(json.dumps({"frame": vs.frame, "fps": round(vs.measured_fps, 1)}), flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        vs.stop()
    print(json.dumps({"streaming": False, "frames": vs.frame,
                      "avg_fps": round(vs.measured_fps, 1)}), flush=True)


def cmd_hold(args):
    hwnd, _, _ = require_window()
    focus(hwnd)
    keys = parse_keys(args.keys)
    for k in keys:
        key_event(k, True)
    time.sleep(args.ms / 1000.0)
    for k in keys:
        key_event(k, False)
    print(f"held {'+'.join(keys)} for {args.ms} ms")


def cmd_act(args):
    hwnd, _, _ = require_window()
    focus(hwnd)
    for step in args.steps.split(","):
        if not step.strip():
            continue
        name, _, ms = step.partition(":")
        ms = int(ms) if ms else 100
        keys = [k for k in parse_keys(name) if k != "NONE"]
        for k in keys:
            key_event(k, True)
        time.sleep(ms / 1000.0)
        for k in keys:
            key_event(k, False)
        time.sleep(0.03)
        print(f"step {name} {ms} ms")


# --------------------------------------------------------------------------- track model
# Oval centerline, mirrored from src/track.rs (half_straight = 90, turn_radius = 48).
HALF_STRAIGHT = 90.0
TURN_RADIUS = 48.0
PI = 3.141592653589793
LAP_LENGTH = 4.0 * HALF_STRAIGHT + 2.0 * PI * TURN_RADIUS


def track_point(s):
    """Point on the centerline at arc length s: (x, z, tangent dx, dz, curvature)."""
    L, R = HALF_STRAIGHT, TURN_RADIUS
    s %= LAP_LENGTH
    if s < 2 * L:  # top straight, heading +X at z = +R
        return -L + s, R, 1.0, 0.0, 0.0
    if s < 2 * L + PI * R:  # left-hand turn around (L, 0)
        phi = PI / 2 - (s - 2 * L) / R
        return L + R * math.cos(phi), R * math.sin(phi), math.sin(phi), -math.cos(phi), 1.0 / R
    if s < 4 * L + PI * R:  # bottom straight, heading -X at z = -R
        return L - (s - (2 * L + PI * R)), -R, -1.0, 0.0, 0.0
    phi = -PI / 2 - (s - (4 * L + PI * R)) / R  # left-hand turn around (-L, 0)
    return -L + R * math.cos(phi), R * math.sin(phi), math.sin(phi), -math.cos(phi), 1.0 / R



def nearest_s(px, pz):
    """Arc length of the centerline point nearest to (px, pz)."""
    L, R = HALF_STRAIGHT, TURN_RADIUS
    candidates = []
    xs = min(max(px, -L), L)
    candidates.append((math.hypot(px - xs, pz - R), xs + L))
    candidates.append((math.hypot(px - xs, pz + R), 2 * L + PI * R + (L - xs)))
    a = max(min(math.atan2(pz, px - L), PI / 2), -PI / 2)
    candidates.append((math.hypot(px - (L + R * math.cos(a)), pz - R * math.sin(a)),
                       2 * L + R * (PI / 2 - a)))
    a = math.atan2(pz, px + L)
    if a > 0:
        a -= 2 * PI
    a = max(min(a, -PI / 2), -3 * PI / 2)
    candidates.append((math.hypot(px - (-L + R * math.cos(a)), pz - R * math.sin(a)),
                       4 * L + PI * R + R * (-PI / 2 - a)))
    d, s = min(candidates)
    return s, d


# --------------------------------------------------------------------------- autopilot
class Driver:
    """Closed-loop keyboard driver: telemetry in, held keys out."""

    def __init__(self, corner_speed, top_speed, brake_decel, lookahead_base, lookahead_gain,
                 steer_deadband, log):
        self.corner_speed = corner_speed
        self.top_speed = top_speed
        self.brake_decel = brake_decel
        self.lookahead_base = lookahead_base
        self.lookahead_gain = lookahead_gain
        self.steer_deadband = steer_deadband
        self.log = log

    def decide(self, st):
        px, pz = st["x"], st["z"]
        fx, fz = st["fx"], st["fz"]
        v = abs(st["speed"]) / 3.6
        s0, lateral = nearest_s(px, pz)
        lookahead = min(max(self.lookahead_base + self.lookahead_gain * v, 7.0), 30.0)
        tx, tz, _, _, _ = track_point(s0 + lookahead)
        dx, dz = tx - px, tz - pz
        cross = fx * dz - fz * dx  # < 0: target is to the left (-Z side)
        dot = fx * dx + fz * dz
        err = math.atan2(cross, dot)
        # Speed target: slowest allowed speed over the road ahead (corner + braking).
        target = self.top_speed
        for d in range(0, 121, 3):
            _, _, _, _, k = track_point(s0 + lookahead + d)
            if k > 0.0:
                allowed = math.sqrt(self.corner_speed ** 2 + 2.0 * self.brake_decel * d)
                target = min(target, allowed)
        want = set()
        if v < target - 1.0:
            want.add("W")
        elif v > target + 1.5:
            want.add("S")
        if err < -self.steer_deadband:
            want.add("A")  # steer left
        elif err > self.steer_deadband:
            want.add("D")  # steer right
        tm = track_point(s0 + 6.0)
        heading_dot = fx * tm[2] + fz * tm[3]
        return want, {"err": err, "target": target, "lateral": lateral, "s": s0,
                      "heading_dot": heading_dot}


def cmd_autopilot(args):
    win = require_window()
    hwnd, pid, _ = win
    run_dir = args.run_dir or latest_run_dir() or os.path.join(RUNS_DIR, time.strftime("%Y%m%d-%H%M%S"))
    shots_dir = os.path.join(run_dir, "shots")
    os.makedirs(shots_dir, exist_ok=True)
    tel = telemetry_path(run_dir)
    vd = args.vision_dir or vision_dir(run_dir)
    vision = None
    if args.vision_fps > 0:
        vision = VisionStream(hwnd, vd, fps=args.vision_fps, scale=args.vision_scale).start()
    events = open(os.path.join(run_dir, "events.log"), "a", encoding="utf-8")
    slog = open(os.path.join(run_dir, "state_log.jsonl"), "a", encoding="utf-8")

    def event(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        events.write(line + "\n")
        events.flush()

    kb = Keyboard()
    drv = Driver(args.corner_speed, args.top_speed, args.brake_decel, args.lookahead_base,
                 args.lookahead_gain, args.steer_deadband, event)
    focus(hwnd)
    st = read_state(tel, retries=60)
    if st is None:
        sys.exit("no telemetry from the game; start it with `race_agent.py start`.")
    start_laps = st["laps"]
    target_laps = start_laps + args.laps
    t_start = time.time()
    last_shot = 0.0
    shot_n = 0
    last_log = 0.0
    lap_seen = start_laps
    lap_t0 = time.time() if st.get("lap_time", 0.0) > 0 else None
    off_track_since = None
    wrong_way_since = None
    stall_since = None
    resets = 0
    finish_at = None
    shots = []

    def take_shot(tag):
        nonlocal shot_n, last_shot
        shot_n += 1
        path = os.path.join(shots_dir, f"{shot_n:03d}-{tag}.png")
        try:
            latest = os.path.join(vd, "latest.png")
            if vision is not None and os.path.isfile(latest) and vision.frame > 0:
                shutil.copyfile(latest, path)
            else:
                grab_window(hwnd, path, scale=args.vision_scale)
            shots.append(path)
        except Exception as exc:  # never let vision break driving
            event(f"shot failed: {exc}")
        last_shot = time.time()

    event(f"autopilot start: laps {start_laps} -> {target_laps}, corner {args.corner_speed} m/s, top {args.top_speed} m/s, vision {args.vision_fps} fps -> {vd}")

    try:
        while True:
            now = time.time()
            if now - t_start > args.max_seconds:
                event("timeout reached")
                break
            if finish_at and now >= finish_at:
                break
            if user32.GetForegroundWindow() != hwnd:
                focus(hwnd)
            st = read_state(tel, retries=2)
            if st is None:
                time.sleep(0.01)
                continue
            if st["laps"] < lap_seen:  # reset happened
                lap_seen = st["laps"]
            want, info = drv.decide(st)
            if finish_at is None:
                kb.set_keys(want)
            else:
                kb.set_keys(set())

            v = abs(st["speed"]) / 3.6
            if now - last_log > 0.2:
                last_log = now
                rec = {"t": round(now - t_start, 2), "x": st["x"], "z": st["z"], "v": round(v, 2),
                       "speed": st["speed"], "err": round(info["err"], 3), "target": round(info["target"], 2),
                       "lateral": round(info["lateral"], 2), "laps": st["laps"],
                       "lap_time": st["lap_time"], "surface": st["surface"], "slip": st["slip"],
                       "keys": "".join(sorted(want))}
                slog.write(json.dumps(rec) + "\n")
            # progress / boundary watchdogs
            if finish_at is None:
                off = st["surface"] != "asphalt"
                off_track_since = (off_track_since or now) if off else None
                wrong = info["heading_dot"] < -0.15
                wrong_way_since = (wrong_way_since or now) if wrong else None
                stall = v < 0.6 and "W" in want
                stall_since = (stall_since or now) if stall else None
                if (now - (off_track_since or now) > 2.0 or now - (wrong_way_since or now) > 1.5
                        or now - (stall_since or now) > 3.0):
                    resets += 1
                    reason = "off track" if off_track_since else ("wrong way" if wrong_way_since else "stall")
                    event(f"watchdog: {reason} at ({st['x']:.1f}, {st['z']:.1f}) -> reset (R) #{resets}")
                    kb.set_keys(set())
                    kb.tap("R", 80)
                    off_track_since = wrong_way_since = stall_since = None
                    lap_t0 = None
                    if resets > args.max_resets:
                        event("too many resets, aborting")
                        break
                    time.sleep(0.8)
                    last_shot = 0.0
                    continue
            # lap completion
            if st["laps"] > lap_seen:
                lap_seen = st["laps"]
                event(f"LAP {lap_seen} COMPLETE at t={now - t_start:.1f}s  best={st['best']}")
                take_shot(f"lap{lap_seen}")
                if lap_seen >= target_laps and finish_at is None:
                    finish_at = time.time() + 0.4
            elif st["laps"] == target_laps and finish_at is None and not args.extra_laps:
                finish_at = time.time() + 0.01
            # vision
            if args.shot_interval > 0 and finish_at is None and now - last_shot >= args.shot_interval:
                take_shot("drive")
            time.sleep(args.period)
    finally:
        kb.set_keys(set())
        if vision is not None:
            vision.stop()
        events.close()
        slog.close()

    summary = {
        "laps_done": lap_seen - start_laps,
        "resets": resets,
        "elapsed_s": round(time.time() - t_start, 1),
        "shots": shots,
        "telemetry": tel,
        "vision_dir": vd,
        "vision_frames": vision.frame if vision else 0,
        "vision_fps": round(vision.measured_fps, 1) if vision else 0.0,
        "final": st,
    }
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


# --------------------------------------------------------------------------- cli
def main():
    if os.name == "nt":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="racing_engine agent pipeline (full window mode + in-window vision)")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("start", help="launch the full game window with agent telemetry")
    p.add_argument("--run-dir", default="")
    p.add_argument("--car", default="", help="vehicle id: zenith_r, muscle, sedan, bosozoku, formula, hypercar")
    p.set_defaults(func=cmd_start)

    p = sub.add_parser("stop", help="stop the game window")
    p.set_defaults(func=cmd_stop)

    p = sub.add_parser("state", help="print the latest telemetry JSON")
    p.add_argument("--run-dir", default="")
    p.set_defaults(func=cmd_state)

    p = sub.add_parser("see", help="capture the game window (in-window vision)")
    p.add_argument("--out", default="")
    p.add_argument("--scale", type=float, default=1.0)
    p.set_defaults(func=cmd_see)

    p = sub.add_parser("vision", help="fast single-frame capture (or read latest live frame)")
    p.add_argument("--out", default="")
    p.add_argument("--run-dir", default="")
    p.add_argument("--latest", action="store_true", help="read the current live vision frame")
    p.add_argument("--scale", type=float, default=0.5)
    p.set_defaults(func=cmd_vision)

    p = sub.add_parser("stream", help="continuous real-time vision channel (latest.png + frame.raw + vision.json)")
    p.add_argument("--fps", type=float, default=15.0)
    p.add_argument("--seconds", type=float, default=0.0, help="0 = run until Ctrl+C")
    p.add_argument("--scale", type=float, default=0.5)
    p.add_argument("--run-dir", default="")
    p.set_defaults(func=cmd_stream)

    p = sub.add_parser("hold", help="hold keys for a duration")
    p.add_argument("keys")
    p.add_argument("ms", type=int)
    p.set_defaults(func=cmd_hold)

    p = sub.add_parser("act", help="run scripted key steps, e.g. W:1500,W+A:900,S:300")
    p.add_argument("steps")
    p.set_defaults(func=cmd_act)

    p = sub.add_parser("autopilot", help="drive the real game for N full laps")
    p.add_argument("--laps", type=int, default=1)
    p.add_argument("--corner-speed", type=float, default=17.0, help="m/s through the turns")
    p.add_argument("--top-speed", type=float, default=36.0, help="m/s on the straights")
    p.add_argument("--brake-decel", type=float, default=7.0, help="m/s^2 used for braking points")
    p.add_argument("--lookahead-base", type=float, default=7.0)
    p.add_argument("--lookahead-gain", type=float, default=0.5)
    p.add_argument("--steer-deadband", type=float, default=0.035, help="radians")
    p.add_argument("--period", type=float, default=0.016, help="control loop period (s)")
    p.add_argument("--shot-interval", type=float, default=3.0, help="seconds between in-window shots (0 = off)")
    p.add_argument("--max-seconds", type=float, default=240.0)
    p.add_argument("--max-resets", type=int, default=4)
    p.add_argument("--extra-laps", action="store_true")
    p.add_argument("--run-dir", default="")
    p.add_argument("--vision-fps", type=float, default=15.0, help="real-time vision capture rate (0 = off)")
    p.add_argument("--vision-scale", type=float, default=0.5, help="vision frame scale")
    p.add_argument("--vision-dir", default="")
    p.set_defaults(func=cmd_autopilot)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
