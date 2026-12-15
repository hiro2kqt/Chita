"""Chita keyboard demo: drive the trained skills in plain MuJoCo with an if-else supervisor.

Skills (checkpoints and the compiled model come from the pod export, see --assets):
  recover  [any fall -> 3 legs]  r91  also used to stand still on three legs
  walk3    [3 legs]              r86  8 travel directions
  standup  [3 -> 2 legs]         r92
  walk2    [2 legs]              r67  forward / sideways / turn commands

Each skill rebuilds its training observation from the MuJoCo state (IMU sensors, projected gravity,
joints relative to its default pose, its own last action, command, gait clock) and maps its action
to joint targets the way its action term did (scale + offset, low-pass filter, stand-up ramp). The
servos are the training DC-motor model: PD (kp 3, kd 0.1) clipped by a linear torque-speed curve,
with a 4-step (20 ms) bus delay.

  .venv/bin/python scripts/chita_play.py                 # one window: scene + keys
  .venv/bin/python scripts/chita_play.py --check         # compare rebuilt observations to the traces
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

_HERE = Path(__file__).resolve().parent
PACKAGED = (_HERE / "assets" / "actors.npz").exists()   # the standalone zip: numpy assets, no torch
ASSETS = _HERE / "assets" if PACKAGED else Path("/mnt/ssd1/octo/play")
LOG_FILE = (_HERE if PACKAGED else _HERE.parent / "logs") / "chita_play.log"
_log_sinks: list = []   # extra sinks (the window's log panel)
_t0 = time.perf_counter()


def log(msg: str):
  """Event log: terminal, logs/chita_play.log and the window's log panel."""
  line = f"{time.perf_counter() - _t0:7.2f}s  {msg}"
  print(line, flush=True)
  with open(LOG_FILE, "a") as f:
    f.write(line + "\n")
  for sink in _log_sinks:
    sink(line)
WALK_DIR = ASSETS  # walk_omnif24_<dir>.json references (copied from the pod)
OMNI_DIRS = (0, 45, 90, 135, 180, 225, 270, 315)
KP, KD, SAT, VLIM, DELAY = 3.0, 0.1, 0.98, 11.9, 4


# ---- policy network (rsl_rl actor: empirical normaliser + ELU MLP) ---------------------------
class Actor:
  def __init__(self, path: Path):
    if PACKAGED:
      z = np.load(ASSETS / "actors.npz")
      n = path.stem
      self.mean, self.std = z[f"{n}/mean"], z[f"{n}/std"]
      self.layers = [(z[f"{n}/w{j}"], z[f"{n}/b{j}"]) for j in range(int(z[f"{n}/layers"]))]
      return
    import torch
    sd = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
    self.mean = sd["obs_normalizer._mean"][0].numpy()
    self.std = sd["obs_normalizer._std"][0].numpy()
    ws = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith("weight")})
    self.layers = [(sd[f"mlp.{i}.weight"].numpy(), sd[f"mlp.{i}.bias"].numpy()) for i in ws]

  def __call__(self, obs: np.ndarray) -> np.ndarray:
    x = (obs - self.mean) / (self.std + 1e-2)  # rsl_rl EmpiricalNormalization eps
    for j, (w, b) in enumerate(self.layers):
      x = w @ x + b
      if j < len(self.layers) - 1:
        x = np.where(x > 0, x, np.expm1(x))  # ELU
    return x


# ---- robot state helpers ---------------------------------------------------------------------
class Robot:
  def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, meta: dict):
    self.m, self.d = m, d
    sid = lambda n: m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, n)]
    self.s_ang, self.s_lin = sid("robot/imu_ang_vel"), sid("robot/imu_lin_vel")
    self.feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"robot/{n}_foot_collision") for n in ("left", "right", "rear")]
    root = int(m.jnt_bodyid[[j for j in range(m.njnt) if m.jnt_type[j] == 0][0]])
    self.floor = {g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] != root}  # not the robot

  def q(self): return self.d.qpos[7:22].copy()
  def qd(self): return self.d.qvel[6:21].copy()
  def ang_vel(self): return self.d.sensordata[self.s_ang:self.s_ang + 3].copy()
  def lin_vel(self): return self.d.sensordata[self.s_lin:self.s_lin + 3].copy()

  def rot(self):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, self.d.qpos[3:7])
    return R.reshape(3, 3)

  def gravity_b(self): return self.rot().T @ np.array([0.0, 0.0, -1.0])
  def tilt_deg(self): return math.degrees(math.acos(np.clip(-self.gravity_b()[2], -1, 1)))

  def yaw(self):
    w, x, y, z = self.d.qpos[3:7]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

  def feet_down(self):
    down = [False, False, False]
    for c in self.d.contact[:self.d.ncon]:
      for i, f in enumerate(self.feet):
        if (c.geom1 == f and c.geom2 in self.floor) or (c.geom2 == f and c.geom1 in self.floor):
          down[i] = True
    return down


# ---- skills ----------------------------------------------------------------------------------
class Skill:
  """Observation and action mapping of one trained skill."""

  def __init__(self, name: str, meta: dict, robot: Robot):
    self.name, self.meta, self.r = name, meta, robot
    self.actor = Actor(ASSETS / f"{name}.pt")
    self.default = np.array(meta["default_joint_pos"])
    self.offset = np.array(meta["offset"]) if name != "standup" else self.default.copy()
    self.scale, self.alpha, self.ramp_s = meta["scale"], meta["alpha"], meta["ramp_s"]
    self.dt = meta["step_dt"]
    self.freq = {"recover": 1.25, "standup": 0.8, "walk2": 1.2}.get(name)
    self.cmd = np.zeros(3)
    self.start()

  def start(self):
    """Called when the supervisor switches to this skill: its clock and filter start here."""
    self.t = 0
    self.last = np.zeros(15)
    self.filt = self.r.q()
    self.ramp_from = self.r.q()

  def obs(self) -> np.ndarray:
    r = self.r
    common = [r.ang_vel(), r.gravity_b(), r.q() - self.default, r.qd(), self.last]
    if self.freq is None:
      raise NotImplementedError
    ph = 2 * math.pi * ((self.t * self.dt * self.freq) % 1.0)
    return np.concatenate([r.lin_vel()] + common + [self.cmd, [math.sin(ph), math.cos(ph)]])

  def act(self) -> np.ndarray:
    o = self.obs()
    a = self.actor(o).astype(np.float64)
    self.last = a
    off = self.offset
    if self.ramp_s:
      u = min(1.0, (self.t + 1) * self.dt / self.ramp_s)  # the env counts the step being taken
      u = u * u * (3 - 2 * u)
      off = self.ramp_from + u * (self.default - self.ramp_from)
    tgt = off + self.scale * a
    if self.alpha:
      self.filt = self.filt + self.alpha * (tgt - self.filt)
      tgt = self.filt
    self.t += 1
    return tgt


class Walk3(Skill):
  """r86 omni walk: the reference-tracking command of MultiWalkCommand, rebuilt."""

  def __init__(self, name, meta, robot):
    self.refs = []
    if PACKAGED:
      z = np.load(ASSETS / "walk3_refs.npz")
      for k in range(len(OMNI_DIRS)):
        a, b, dyaw, ang = z[f"{k}/meta"]
        self.refs.append(dict(Q=z[f"{k}/Q"], YAW=z[f"{k}/YAW"], F=z[f"{k}/F"], U=z[f"{k}/U"], a=int(a), b=int(b),
                              dyaw=float(dyaw), dir=float(ang)))
      self.ref = 0
      super().__init__(name, meta, robot)
      return
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from mjlab_tripod.tasks.walk_imitate import build_walk, find_cycle
    for dg in OMNI_DIRS:
      p = WALK_DIR / f"walk_omnif24_{dg}.json"
      Q, Z, G, XY, YAW, F, U, S = build_walk(p, meta["joint_names"], meta["step_dt"])
      mt = json.loads(p.read_text())
      a, b = find_cycle(F, S, int(mt.get("loop_from_step", 0)), int(mt.get("loop_steps", 3)))
      d = XY[b] - XY[a]
      ang = math.radians(mt["travel_dir"]) if "travel_dir" in mt else math.atan2(d[1], d[0])
      self.refs.append(dict(Q=np.asarray(Q), YAW=np.asarray(YAW), F=np.asarray(F), U=np.asarray(U), a=a, b=b,
                            dyaw=float(YAW[b] - YAW[a]), dir=ang))
    self.ref = 0
    super().__init__(name, meta, robot)

  def start(self):
    super().start()
    self.h0 = self.r.yaw()

  def _i(self):
    """Reference frame: the command's step counter runs one ahead of the policy's (it is updated
    before the observation is taken)."""
    rf = self.refs[self.ref]
    a, b = rf["a"], rf["b"]
    t = self.t + 1
    return a + (t - a) % (b - a) if t >= b else t

  def obs(self):
    rf, r = self.refs[self.ref], self.r
    i = self._i()
    a, L = rf["a"], rf["b"] - rf["a"]
    ph = 2 * math.pi * ((i - a) % L) / L
    f1 = np.eye(4)[int(rf["F"][i])]
    cmd = np.concatenate([[math.sin(ph), math.cos(ph)], rf["Q"][i], f1, [float(rf["U"][i])],
                          [math.sin(rf["dir"]), math.cos(rf["dir"])]])
    ramp = min(1.0, max(0, i - a) / L)
    target_yaw = rf["YAW"][i] - ramp * rf["dyaw"] + self.h0
    e = r.yaw() - target_yaw
    return np.concatenate([r.ang_vel(), r.gravity_b(), r.q() - self.default, r.qd(), self.last, cmd,
                           [math.sin(e), math.cos(e)]])


# ---- simulator with the training servo model --------------------------------------------------
class Sim:
  def __init__(self, terrain: bool = False):
    self.meta = json.loads((ASSETS / "meta.json").read_text())
    self.terrain = json.loads((ASSETS / "terrain.json").read_text()) if terrain else None
    self.m = mujoco.MjModel.from_binary_path(str(ASSETS / ("chita_terrain.mjb" if terrain else "chita.mjb")))
    self.d = mujoco.MjData(self.m)
    self.spot = (0, 0)   # terrain (column, row) the robot is placed at
    self.robot = Robot(self.m, self.d, self.meta["recover"])
    self.buf = deque(maxlen=DELAY + 1)
    self.reset()
    self.skills = {n: (Walk3 if n == "walk3" else Skill)(n, self.meta[n], self.robot) for n in self.meta}

  def ground_z(self, x, y):
    gid = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(self.m, self.d, np.array([x, y, 2.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, gid)
    return 2.0 - dist if dist >= 0 else 0.0

  def place_xy(self):
    """Start point: flat ground, or 0.5 m before the centre of the chosen terrain patch, facing it."""
    if not self.terrain:
      return 0.0, 0.0
    col, row = self.spot
    o = self.terrain["origins"][row][col]
    return o[0] - 0.5, o[1]

  def reset(self):
    mujoco.mj_resetData(self.m, self.d)
    x, y = self.place_xy()
    self.d.qpos[2] = 5.0                     # robot out of the way of the ground ray
    mujoco.mj_forward(self.m, self.d)
    self.d.qpos[7:22] = self.meta["recover"]["default_joint_pos"]
    self.d.qpos[0], self.d.qpos[1] = x, y
    self.d.qpos[2] = self.ground_z(x, y) + 0.13
    mujoco.mj_forward(self.m, self.d)
    self.target = self.d.qpos[7:22].copy()
    self.buf.clear()

  def physics_step(self):
    self.buf.append(self.target.copy())
    tgt = self.buf[0]
    q, qd = self.robot.q(), self.robot.qd()
    tau = KP * (tgt - q) - KD * qd
    hi = np.clip(SAT * (1 - qd / VLIM), 0, SAT)
    lo = np.clip(SAT * (-1 - qd / VLIM), -SAT, 0)
    self.d.ctrl[:] = np.clip(tau, lo, hi)
    mujoco.mj_step(self.m, self.d)


# ---- check: rebuilt observations vs the training env --------------------------------------------
def check():
  sim = Sim()
  for name, sk in sim.skills.items():
    tr = np.load(ASSETS / f"{name}_trace.npz")
    worst, wi = 0.0, None
    sk.start()
    for k in range(len(tr["obs"])):
      sim.d.qpos[:] = tr["qpos"][k]; sim.d.qvel[:] = tr["qvel"][k]
      mujoco.mj_forward(sim.m, sim.d)
      sim.d.sensordata[:len(tr["sensordata"][k])] = tr["sensordata"][k]
      sk.t = int(tr["t"][k])
      sk.last = tr["action"][k - 1] if k else np.zeros(15)
      if sk.freq is not None:
        sk.cmd = tr["obs"][k][54:57]
      if name == "walk3" and k == 0:
        sk.h0 = sim.robot.yaw()
      o = sk.obs()
      err = np.abs(o - tr["obs"][k])
      if err.max() > worst:
        worst, wi = err.max(), (k, int(err.argmax()))
    a_err = max(np.abs(sk.actor(tr["obs"][k]) - tr["action"][k]).max() for k in range(len(tr["obs"])))
    print(f"{name:8s} obs max error {worst:.2e} at (step, index) {wi};  policy output vs trace {a_err:.2e}")


# ---- supervisor + keyboard ---------------------------------------------------------------------
HELP = """Hold to move, release to stop (arrow keys work as W A S D too):
  W / S = forward / back,  A / D = left / right,  W+A, W+D, S+A, S+D = diagonals
  3-leg mode: eight travel directions.  2-leg mode: also Q / E = turn left / right, Shift = faster
  U = stand up on two legs (from three legs)        R = reset the robot
  Obstacle field: 1 flat  2 bumps  3 blocks  4 slope  5 waves  6 stairs up  7 stairs down,  G = next difficulty (1-4)
  Falls are caught automatically: recover -> three legs."""
# (forward, left) of the held keys -> three-leg travel direction (deg, 0 = forward, 90 = left)
DIR_OF = {(1, 0): 0, (1, 1): 45, (0, 1): 90, (-1, 1): 135, (-1, 0): 180, (-1, -1): 225, (0, -1): 270, (1, -1): 315}


class Supervisor:
  def __init__(self, sim: Sim):
    self.sim, self.mode, self.t_mode, self.note = sim, "recover", 0.0, ""
    self.walk_dir = None
    self.cmd2 = np.zeros(3)
    self.held: set[str] = set()   # movement keys currently held down
    self.switch("recover")

  def switch(self, mode, why: str = ""):
    if mode != getattr(self, "mode", None) or why:
      log(f"MODE {getattr(self, 'mode', '-')} -> {mode}" + (f"  ({why})" if why else ""))
    self.mode, self.t_mode = mode, 0.0
    self.sim.skills[mode].start()

  def key(self, k: str):
    """One-shot keys (movement keys are read from self.held every tick)."""
    k = k.lower()
    if k == "r":
      log("KEY R: reset"); self.sim.reset(); self.held.clear(); self.switch("recover", "reset")
    elif k == "u" and self.mode in ("recover", "walk3"):
      self.switch("standup", "key U")
    elif k == "u":
      log(f"KEY U ignored in mode {self.mode}")
    elif self.sim.terrain and k in "1234567" and len(k) == 1:
      self.sim.spot = (int(k) - 1, self.sim.spot[1]); self._goto()
    elif self.sim.terrain and k == "g":
      self.sim.spot = (self.sim.spot[0], (self.sim.spot[1] + 1) % 4); self._goto()

  def _goto(self):
    col, row = self.sim.spot
    log(f"TERRAIN {self.sim.terrain['names'][col]} level {row + 1}/4")
    self.sim.reset(); self.held.clear(); self.switch("recover", "moved to a terrain")

  def _read_held(self):
    h = self.held
    fwd = ("w" in h) - ("s" in h)
    left = ("a" in h) - ("d" in h)
    self.walk_dir = DIR_OF.get((fwd, left))
    fast = "shift" in h
    self.cmd2[:] = [0.55 if fast else 0.3, 0.0, 0.0] if fwd > 0 else [-0.1 if fwd < 0 else 0.0, 0.0, 0.0]
    self.cmd2[1] = 0.05 * left
    self.cmd2[2] = 0.6 * (("q" in h) - ("e" in h))

  def tick(self):
    """One policy step (50 Hz): pick the mode, run its skill."""
    r, dt = self.sim.robot, 0.02
    self._read_held()
    tilt, feet = r.tilt_deg(), r.feet_down()
    self.t_mode += dt
    if tilt > 50 and self.mode != "recover" and self.t_mode > 0.3:
      self.note = f"fell in {self.mode} -> recover"; self.switch("recover", f"tilt {tilt:.0f} deg: fell")
    elif self.mode == "recover" and self.walk_dir is not None and all(feet) and tilt < 25 and self.t_mode > 0.4:  # 25: standing on a slope or a stair edge
      self.switch("walk3")
    elif self.mode == "walk3" and self.walk_dir is None:
      self.switch("recover")
    elif self.mode == "standup" and self.t_mode > 3.0 and feet[0] and feet[1] and tilt < 25:
      self.switch("walk2")
    sk = self.sim.skills[self.mode]
    if self.mode == "walk3":
      want = OMNI_DIRS.index(self.walk_dir)
      if want != sk.ref:
        sk.ref = want; sk.start()
    if self.mode == "walk2":
      sk.cmd = self.cmd2.copy()
    self.sim.target = sk.act()

  def status(self):
    r = self.sim.robot
    extra = f"dir {self.walk_dir}" if self.mode in ("recover", "walk3") else f"cmd vx {self.cmd2[0]:+.2f} vy {self.cmd2[1]:+.2f} wz {self.cmd2[2]:+.1f}"
    ter = ""
    if self.sim.terrain:
      col, row = self.sim.spot
      ter = f"{self.sim.terrain['names'][col]} L{row + 1} | "
    return f"{ter}mode {self.mode:8s} {extra} | tilt {r.tilt_deg():4.0f} deg | feet {''.join('X' if f else '.' for f in r.feet_down())} | {self.note}"


class KeyPoller:
  """Physical key state polled every frame, so input methods (ibus, Telex) and key auto-repeat do not
  matter: on Linux XQueryKeymap, on Windows GetAsyncKeyState, on macOS CGEventSourceKeyState.
  Raises OSError if none is available (then key events are used)."""

  def __init__(self):
    import ctypes, platform
    self.ct, osn = ctypes, platform.system()
    if osn == "Windows":
      self.u = ctypes.windll.user32
      vk = {"w": [0x57, 0x26], "s": [0x53, 0x28], "a": [0x41, 0x25], "d": [0x44, 0x27], "q": [0x51], "e": [0x45], "shift": [0x10]}
      self.held = lambda: {k for k, cs in vk.items() if any(self.u.GetAsyncKeyState(c) & 0x8000 for c in cs)}
    elif osn == "Darwin":
      q = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
      q.CGEventSourceKeyState.restype = ctypes.c_bool
      mk = {"w": [13, 126], "s": [1, 125], "a": [0, 123], "d": [2, 124], "q": [12], "e": [14], "shift": [56, 60]}
      self.held = lambda: {k for k, cs in mk.items() if any(q.CGEventSourceKeyState(0, c) for c in cs)}
    else:
      x = ctypes.CDLL("libX11.so.6")
      x.XOpenDisplay.restype = ctypes.c_void_p
      x.XStringToKeysym.restype = ctypes.c_ulong
      d = x.XOpenDisplay(None)
      if not d:
        raise OSError("no X display")
      names = {"w": ["w", "Up"], "s": ["s", "Down"], "a": ["a", "Left"], "d": ["d", "Right"], "q": ["q"], "e": ["e"],
               "shift": ["Shift_L", "Shift_R"]}
      codes = {k: [x.XKeysymToKeycode(ctypes.c_void_p(d), x.XStringToKeysym(n.encode())) for n in v] for k, v in names.items()}
      buf = (ctypes.c_char * 32)()

      def held():
        x.XQueryKeymap(ctypes.c_void_p(d), buf)
        bits = bytes(buf)
        return {k for k, cs in codes.items() if any(c and bits[c // 8] >> (c % 8) & 1 for c in cs)}
      self.held = held


def run(flat: bool = False):
  """One window: the scene is rendered off-screen into the key window (no MuJoCo viewer, so no
  viewer shortcuts eat the keys). The camera follows the robot; [ and ] turn it."""
  import os
  # An input method (ibus / fcitx, e.g. Vietnamese Telex) eats letter keys such as W A S D as
  # accent keys before Tk sees them: turn input methods off for this window only.
  os.environ["XMODIFIERS"] = "@im=none"
  import tkinter as tk
  from PIL import Image, ImageTk
  sim = Sim(terrain=(not flat) and (ASSETS / "chita_terrain.mjb").exists())
  sup = Supervisor(sim)
  W, H = 800, 560
  sim.m.vis.global_.offwidth, sim.m.vis.global_.offheight = W, H
  ren = mujoco.Renderer(sim.m, H, W)
  cam = mujoco.MjvCamera()
  cam.distance, cam.elevation, cam.azimuth = 0.9, -20, 135
  root = tk.Tk(); root.title("Chita")
  img_lbl = tk.Label(root); img_lbl.pack()
  st = tk.StringVar(); tk.Label(root, textvariable=st, font=("Courier", 12, "bold")).pack(padx=10, pady=4)
  bar = tk.Frame(root); bar.pack(pady=2)
  trail = {"on": False, "pts": []}
  rec_txt = tk.StringVar(value="Record path (T)")

  def toggle_rec():
    trail["on"] = not trail["on"]
    rec_txt.set("Stop recording (T)" if trail["on"] else "Record path (T)")
    root.focus_set()

  def clear_path():
    trail["pts"].clear()
    root.focus_set()
  tk.Button(bar, textvariable=rec_txt, command=toggle_rec, width=18).pack(side="left", padx=4)
  tk.Button(bar, text="Clear path (Y)", command=clear_path, width=14).pack(side="left", padx=4)
  tk.Label(root, text=HELP + "\n  [ ] = turn the camera   T = record path on/off   Y = clear path",
           justify="left", font=("Courier", 10)).pack(padx=10, pady=4)
  logbox = tk.Text(root, height=8, width=100, font=("Courier", 9), takefocus=0)
  logbox.pack(padx=10, pady=(0, 8), fill="x")

  def to_box(line):
    logbox.configure(state="normal")
    logbox.insert("end", line + "\n")
    if int(logbox.index("end-1c").split(".")[0]) > 300:
      logbox.delete("1.0", "50.0")
    logbox.see("end")
    logbox.configure(state="disabled")   # read-only; key presses still reach the window bindings
  _log_sinks.append(to_box)
  LOG_FILE.parent.mkdir(exist_ok=True)
  log(f"start; log file {LOG_FILE}")
  MOVE = {"w", "a", "s", "d", "q", "e", "shift"}

  ARROWS = {"up": "w", "down": "s", "left": "a", "right": "d"}  # arrows = W A S D

  def norm(e):
    k = e.keysym.lower()
    return "shift" if k.startswith("shift") else ARROWS.get(k, k)

  try:
    poller = KeyPoller()
  except (OSError, AttributeError):
    poller = None
  log("keys: " + ("physical key state polled every frame" if poller else "no key-state API, using key events"))

  ev_held: set = set()   # from key events: a backup when polling sees nothing (e.g. macOS permission)

  def on_release(e):
    ev_held.discard(norm(e))

  def on_key(e):
    k = norm(e)
    if k in MOVE:
      ev_held.add(k)
      return
    log(f"KEY {k}")
    if k == "t":
      toggle_rec()
    elif k == "y":
      clear_path()
    elif k == "bracketleft":
      cam.azimuth -= 15
    elif k == "bracketright":
      cam.azimuth += 15
    else:
      sup.key(k)
  root.bind("<KeyPress>", on_key)
  root.bind("<KeyRelease>", on_release)
  # Focus events also fire for child widgets and pointer moves; act only when the whole window
  # really lost / gained the keyboard focus (checked a moment later), else held keys got cleared
  # every few frames and the robot stopped.
  focus = {"in": True}

  def focus_check():
    has = root.focus_displayof() is not None
    if has == focus["in"]:
      return
    focus["in"] = has
    log(f"FOCUS {'in' if has else 'out'}")
    if not has:
      ev_held.clear()    # never keep walking after the window loses the focus
  root.bind("<FocusOut>", lambda e: root.after(50, focus_check))
  root.bind("<FocusIn>", lambda e: root.after(50, focus_check))

  state = {"next": time.perf_counter()}

  def frame():
    now = time.perf_counter()
    h = ((poller.held() if poller else set()) | ev_held) if focus["in"] else set()
    if h != sup.held:
      log(f"KEYS held {sorted(h)}")
    sup.held = h
    n = 0
    while state["next"] <= now and n < 5:      # keep sim time = wall time, at most 5 steps behind
      sup.tick()
      for _ in range(4):
        sim.physics_step()
      state["next"] += 0.02
      n += 1
    if state["next"] < now:
      state["next"] = now
    cam.lookat[:] = sim.d.qpos[:3]
    if trail["on"]:
      p = np.array([sim.d.qpos[0], sim.d.qpos[1], 0.002])
      if not trail["pts"] or np.linalg.norm(p - trail["pts"][-1]) > 0.005:
        trail["pts"].append(p)
        del trail["pts"][:-3000]
    ren.update_scene(sim.d, cam)
    sc = ren.scene
    for a, b in zip(trail["pts"][:-1], trail["pts"][1:]):  # the trunk's path on the floor, red line
      if sc.ngeom >= sc.maxgeom:
        break
      g = sc.geoms[sc.ngeom]
      mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                          np.array([0.9, 0.15, 0.15, 1.0], dtype=np.float32))
      mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.002, a, b)
      sc.ngeom += 1
    photo = ImageTk.PhotoImage(Image.fromarray(ren.render()))
    img_lbl.configure(image=photo); img_lbl.image = photo
    st.set(sup.status())
    if now - state.get("log", 0) > 1.0 and (sup.held or sup.mode != "recover"):
      state["log"] = now
      log(f"STATUS held {sorted(sup.held)}  {sup.status()}  xy {sim.d.qpos[0]:+.2f} {sim.d.qpos[1]:+.2f}")
    root.after(15, frame)

  root.after(15, frame)
  root.focus_force()
  root.mainloop()


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--check", action="store_true")
  ap.add_argument("--flat", action="store_true", help="flat ground only (no obstacle field)")
  a = ap.parse_args()
  check() if a.check else run(a.flat)
