"""Slow statically balanced crawl, re-planned after every step from the simulated state.

Same primitives as step_demo.py (shift the hips, lift, curl the leg up, extend
forward and step down, lean the trunk forward). step_demo.py planned all steps
in advance and drifted: a few mm of foot slip per step made later plans wrong.
Here each step is planned from where the trunk and the three feet really are,
then played on the servos: tried twice from a saved simulator state to learn
the servo-sag offsets (ILC), then played for real and recorded.

    uv run python scripts/step_demo_cl.py --model .../scene.xml [--stride 0.03] [--cycles 3]
"""

import argparse
import sys
from pathlib import Path

import imageio
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
import knee_demo as KD  # noqa: E402
import reach_keyframes as K  # noqa: E402
import step_demo as SD  # noqa: E402

ORDER = ("rear", "left", "right")


def x_from_sim(d):
  q = d.qpos
  rv = Rotation.from_quat([q[4], q[5], q[6], q[3]]).as_rotvec()
  return np.concatenate([q[0:3], rv, q[7:]])


def plan_step(pl, x, P, foot, stride, lift_h, curl_h, fwd):
  f = K.FEET.index(foot)
  stance = [i for i in range(3) if i != f]
  pl.P0 = P.copy()
  pl.set(pl.qpos(x))
  m0 = pl.margin(stance)
  shift = K.path(pl, x, f, stance, 10, margin_from=m0, margin_to=K.MARGIN, foot_from=P[f], foot_to=P[f])
  up = P[f] + np.array([0, 0, lift_h])
  lift = K.path(pl, shift[-1], f, stance, 5, foot_from=P[f], foot_to=up)
  shank = pl.m.body(f"{foot}_shank").id
  pl.set(pl.qpos(lift[-1]))
  kz0 = pl.d.xpos[shank][2]
  curl, xc = [], lift[-1]
  for i in range(1, 6):
    xc = KD.knee_solve(pl, xc, f, stance, kz0 + i / 5 * curl_h, foot_min=lift_h - 0.005, x_ref=xc)
    curl.append(xc)
  pl.set(pl.qpos(curl[-1]))
  pc = pl.soles()[f]
  new = P[f] + stride * fwd
  new[2] = P[f][2]
  ext = K.path(pl, curl[-1], f, stance, 8, foot_from=pc, foot_to=new + np.array([0, 0, lift_h]))
  place = K.path(pl, ext[-1], f, stance, 5, foot_from=new + np.array([0, 0, lift_h]), foot_to=new)
  pl.set(pl.qpos(place[-1]))
  P2 = P.copy()
  P2[f] = pl.soles()[f]
  lean = SD.body_path(pl, place[-1], P2, stride / 3 * fwd[:2], 6)
  return [(f"{foot}: shift", shift, f), (f"{foot}: lift", lift, f), (f"{foot}: curl", curl, f),
          (f"{foot}: extend", ext, f), (f"{foot}: step down", place, f), (f"{foot}: lean forward", lean, None)]


class Sim:
  def __init__(self, model, record):
    self.rb = K.Robot(model)
    m, d = self.rb.m, self.rb.d
    jidx = {m.joint(j).name: j - 1 for j in range(1, m.njnt)}
    self.act_j = [jidx[m.actuator(a).name] for a in range(m.nu)]
    mujoco.mj_resetData(m, d)
    d.qpos[:] = self.rb.q0
    d.qpos[2] += 0.003
    d.ctrl[:] = self.ctrl_of(np.concatenate([self.rb.q0[0:3], [0, 0, 0], self.rb.q0[7:]]))
    mujoco.mj_forward(m, d)
    self.sub = int(round(1 / (50 * m.opt.timestep)))
    for _ in range(100):
      self.step()
    self.frames = [] if record else None
    if record:
      self.r = mujoco.Renderer(m, 480, 640)
      self.cam = mujoco.MjvCamera()
      self.cam.distance, self.cam.elevation, self.cam.azimuth = 0.7, -30, 120

  def ctrl_of(self, x):
    return np.array([x[6 + j] for j in self.act_j])

  def step(self):
    for _ in range(self.sub):
      mujoco.mj_step(self.rb.m, self.rb.d)

  def state(self):
    m, d = self.rb.m, self.rb.d
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    s = np.zeros(mujoco.mj_stateSize(m, spec))
    mujoco.mj_getState(m, d, s, spec)
    return s

  def restore(self, s):
    mujoco.mj_setState(self.rb.m, self.rb.d, s, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(self.rb.m, self.rb.d)

  def play(self, segs, offsets, label, record, seconds=1.2, hold=0.2):
    """Play segments; returns per-segment joint errors and max foot heights."""
    from PIL import Image, ImageDraw
    rb, d = self.rb, self.rb.d
    prev = d.ctrl.copy()
    errs, hmax = [], []
    trunk = rb.m.body("trunk_base").id
    for si, (name, xs, foot) in enumerate(segs):
      ramp = np.linspace(offsets[si - 1] if si else np.zeros_like(offsets[0]), offsets[si], len(xs) + 1)[1:]
      pts = np.vstack([prev, np.array([self.ctrl_of(x) for x in xs]) + ramp])
      n = int((seconds + hold) * 50)
      h = 0.0
      for k in range(n):
        s = min(1.0, k / (seconds * 50))
        s = s * s * (3 - 2 * s)
        u = s * (len(pts) - 1)
        i0 = min(int(u), len(pts) - 2)
        d.ctrl[:] = pts[i0] + (u - i0) * (pts[i0 + 1] - pts[i0])
        self.step()
        if foot is not None:
          h = max(h, rb.corners(foot)[:, 2].min())
        if record and self.frames is not None:
          self.cam.lookat[:] = d.xpos[trunk]
          self.r.update_scene(d, self.cam)
          im = Image.fromarray(self.r.render())
          dr = ImageDraw.Draw(im)
          z = rb.corners(foot)[:, 2].min() if foot is not None else 0.0
          dr.rectangle((0, 0, im.width, 30), fill=(0, 0, 0))
          dr.text((8, 7), f"{label}  {name}   foot {1000 * z:4.0f} mm   trunk x {1000 * d.qpos[0]:+.0f} mm",
                  fill=(255, 255, 255), font_size=15)
          self.frames.append(np.asarray(im))
      errs.append(self.ctrl_of(xs[-1]) - np.array([d.qpos[7 + j] for j in self.act_j]))
      hmax.append(h)
      prev = pts[-1]
    return errs, hmax


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", type=Path, required=True)
  ap.add_argument("--stride", type=float, default=0.03)
  ap.add_argument("--cycles", type=int, default=3)
  ap.add_argument("--lift", type=float, default=0.03)
  ap.add_argument("--curl", type=float, default=0.03)
  ap.add_argument("--max-tilt", type=float, default=15.0)
  ap.add_argument("--tries", type=int, default=2, help="ILC tries per step before the recorded play")
  ap.add_argument("--out", type=Path, default=Path("logs/step_demo_cl"))
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  K.MAX_TILT = np.radians(args.max_tilt)
  np.random.seed(0)
  pl = K.Robot(args.model)        # planner (kinematics only)
  sim = Sim(args.model, record=True)
  fwd = np.array([1.0, 0.0, 0.0])
  x0 = sim.rb.d.qpos[0]
  for cyc in range(args.cycles):
    for foot in ORDER:
      d = sim.rb.d
      mujoco.mj_forward(sim.rb.m, d)
      x = x_from_sim(d)
      P = np.array([d.site_xpos[s].copy() for s in sim.rb.sites])
      try:
        segs = plan_step(pl, x, P, foot, args.stride, args.lift, args.curl, fwd)
      except Exception as e:  # noqa: BLE001
        print(f"plan failed: {e}")
        break
      saved = sim.state()
      offsets = [np.zeros(sim.rb.m.nu) for _ in segs]
      for t in range(args.tries):
        errs, _ = sim.play(segs, offsets, "", record=False)
        sim.restore(saved)
        offsets = [o + e for o, e in zip(offsets, errs)]
      _, h = sim.play(segs, offsets, f"cycle {cyc + 1}", record=True)
      tilt = np.degrees(np.arccos(np.clip(d.xmat[sim.rb.m.body("trunk_base").id][8], -1, 1)))
      print(f"cycle {cyc + 1} {foot:5s}: foot up (lift/curl/extend) {1000 * h[1]:.0f}/{1000 * h[2]:.0f}/{1000 * h[3]:.0f} mm, "
            f"trunk x {1000 * (d.qpos[0] - x0):+.0f} mm, y {1000 * d.qpos[1]:+.0f} mm, tilt {tilt:.1f} deg", flush=True)
      if tilt > 45:
        print("fell")
        break
  mp4 = args.out / "step_cl.mp4"
  imageio.mimwrite(mp4, sim.frames, fps=50, macro_block_size=1)
  print(f"video {mp4}")


if __name__ == "__main__":
  main()
