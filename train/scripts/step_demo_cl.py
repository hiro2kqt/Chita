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


def yaw_of(x):
  return Rotation.from_rotvec(x[3:6]).as_euler("zyx")[0]


HOLD_HEADING = False  # targets in the fixed travel frame instead of the trunk's current heading
PULL = True           # with HOLD_HEADING: pull the trunk back to the travel line after every step
LATERAL = 0.0         # sideways offset (m) added to foot targets, set per cycle by --cycle-correct


def nominal_target(pl, x, f, ahead):
  """Where SPIDER would put foot f relative to the trunk, moved `ahead` (world xy)."""
  yaw = 0.0 if HOLD_HEADING else yaw_of(x)
  c, s = np.cos(yaw), np.sin(yaw)
  off = NOMINAL[f]
  t = x[:2] + np.array([c * off[0] - s * off[1], s * off[0] + c * off[1]]) + ahead + np.array([0.0, LATERAL])
  return np.array([t[0], t[1], NOMINAL_Z[f]])


def move_foot(pl, x, P, foot, target, lift_h, curl_h, tag):
  """Shift over the other two feet, lift, curl up, carry the foot to target, put it down."""
  f = K.FEET.index(foot)
  stance = [i for i in range(3) if i != f]
  pl.P0 = P.copy()
  pl.set(pl.qpos(x))
  m0 = pl.margin(stance)
  shift = K.path(pl, x, f, stance, 10, margin_from=m0, margin_to=K.MARGIN, foot_from=P[f], foot_to=P[f])
  up = P[f] + np.array([0, 0, lift_h])
  lift = K.path(pl, shift[-1], f, stance, 5, foot_from=P[f], foot_to=up)
  segs = [(f"{foot}: shift", shift, f), (f"{foot}: lift", lift, f)]
  last = lift[-1]
  if curl_h > 0:
    shank = pl.m.body(f"{foot}_shank").id
    pl.set(pl.qpos(last))
    kz0 = pl.d.xpos[shank][2]
    curl, xc = [], last
    for i in range(1, 6):
      xc = KD.knee_solve(pl, xc, f, stance, kz0 + i / 5 * curl_h, foot_min=lift_h - 0.005, x_ref=xc)
      curl.append(xc)
    segs.append((f"{foot}: curl", curl, f))
    last = curl[-1]
  pl.set(pl.qpos(last))
  pc = pl.soles()[f]
  tgt = target.copy()
  tgt[2] = P[f][2]
  carry = K.path(pl, last, f, stance, 8, foot_from=pc, foot_to=tgt + np.array([0, 0, lift_h]))
  place = K.path(pl, carry[-1], f, stance, 5, foot_from=tgt + np.array([0, 0, lift_h]), foot_to=tgt)
  segs += [(f"{foot}: {tag}", carry, f), (f"{foot}: put down", place, f)]
  pl.set(pl.qpos(place[-1]))
  P2 = P.copy()
  P2[f] = pl.soles()[f]
  return segs, place[-1], P2


def arc_step(pl, x, P, foot, target, lift_h, tag):
  """Shift over the other two feet, then one continuous arc: up, across, down onto target."""
  f = K.FEET.index(foot)
  stance = [i for i in range(3) if i != f]
  pl.P0 = P.copy()
  pl.set(pl.qpos(x))
  m0 = pl.margin(stance)
  shift = K.path(pl, x, f, stance, 8, margin_from=m0, margin_to=K.MARGIN, foot_from=P[f], foot_to=P[f])
  tgt = target.copy()
  tgt[2] = P[f][2]
  a = K.path(pl, shift[-1], f, stance, 3, foot_from=P[f], foot_to=P[f] + [0, 0, lift_h])
  mid = 0.5 * (P[f] + tgt) + np.array([0, 0, lift_h * 1.2])
  b = K.path(pl, a[-1], f, stance, 3, foot_from=P[f] + [0, 0, lift_h], foot_to=mid)
  c = K.path(pl, b[-1], f, stance, 3, foot_from=mid, foot_to=tgt + [0, 0, lift_h])
  e = K.path(pl, c[-1], f, stance, 3, foot_from=tgt + [0, 0, lift_h], foot_to=tgt)
  pl.set(pl.qpos(e[-1]))
  P2 = P.copy()
  P2[f] = pl.soles()[f]
  return [(f"{foot}: shift", shift, f), (f"{foot}: {tag}", a + b + c + e, f)], e[-1], P2


def plan_step(pl, x, P, foot, stride, lift_h, curl_h, fwd, mode="forward"):
  f = K.FEET.index(foot)
  segs = []
  if mode == "forward":     # step the foot a stride ahead, lean a third of it
    segs, x2, P2 = move_foot(pl, x, P, foot, P[f] + stride * fwd, lift_h, curl_h, "extend forward")
    lean_d = stride / 3
  elif mode == "nominal":   # step the foot back to its SPIDER place relative to a trunk a stride ahead
    segs, x2, P2 = move_foot(pl, x, P, foot, nominal_target(pl, x, f, stride * fwd[:2]), lift_h, curl_h, "to nominal")
    lean_d = stride / 3
  elif mode == "arc":       # one arc to the place SPIDER wants relative to a trunk a stride ahead,
    # pulled in toward the trunk by INWARD (the tuck idea without a second lift)
    tgt = nominal_target(pl, x, f, stride * fwd[:2])
    centre = np.array([x[0] + stride * fwd[0], x[1] + stride * fwd[1], tgt[2]])
    tgt = tgt + INWARD * (centre - tgt)
    segs, x2, P2 = arc_step(pl, x, P, foot, tgt, lift_h, "step")
    lean_d = stride / 3
  else:                     # tuck: foot tucked in under the trunk, push the trunk, then the foot out again
    inward = P[f] + 0.5 * (np.array([x[0], x[1], P[f][2]]) - P[f])
    s1, x1, P1 = move_foot(pl, x, P, foot, inward, lift_h, curl_h, "tuck in")
    push = SD.body_path(pl, x1, P1, stride * fwd[:2], 8)
    s2, x2, P2 = move_foot(pl, push[-1], P1, foot, nominal_target(pl, push[-1], f, np.zeros(2)), lift_h, 0.0, "out to nominal")
    segs = s1 + [(f"{foot}: push trunk", push, None)] + s2
    lean_d = 0.0
  if lean_d > 0:
    pl.P0 = P2.copy()
    d = lean_d * fwd[:2]
    if HOLD_HEADING and PULL:  # also pull the trunk back onto the travel line (y = 0)
      d = d + np.array([0.0, -0.5 * x2[1]])
    lean = SD.body_path(pl, x2, P2, d, 6, hold_yaw=HOLD_HEADING and PULL)
    segs.append((f"{foot}: lean forward", lean, None))
  return segs


NOMINAL = None
NOMINAL_Z = None
INWARD = 0.0


LEG_LABEL = {0: "1", 1: "2", 2: "3"}  # left, right, rear (tail)


def project(cam, m, p, w, h):
  """Pixel position of world point p for a free MjvCamera (lookat/distance/azimuth/elevation)."""
  az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
  fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
  pos = np.array(cam.lookat) - cam.distance * fwd
  right = np.cross(fwd, [0, 0, 1.0])
  right /= np.linalg.norm(right)
  up = np.cross(right, fwd)
  v = np.asarray(p) - pos
  zc = np.dot(v, fwd)
  if zc <= 1e-6:
    return None
  f = 0.5 * h / np.tan(np.radians(m.vis.global_.fovy) / 2)
  return (w / 2 + f * np.dot(v, right) / zc, h / 2 - f * np.dot(v, up) / zc)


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

  def foot_load(self, f):
    """Share of the robot's weight carried by foot f (normal contact forces with the floor)."""
    m, d = self.rb.m, self.rb.d
    g = self.rb.foot_geom(f)
    tot = 0.0
    fr = np.zeros(6)
    for i in range(d.ncon):
      c = d.contact[i]
      if g in (c.geom1, c.geom2) and 0 in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]):
        mujoco.mj_contactForce(m, d, i, fr)
        tot += abs(fr[0])
    return tot / (m.body_subtreemass[1] * 9.81)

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
          fl = getattr(self, "fixed_lookat", None)  # a still camera (whole path in view) or one that follows
          self.cam.lookat[:] = d.xpos[trunk] if fl is None else fl
          self.r.update_scene(d, self.cam)
          if getattr(self, "decorate", None):  # extra markers (planned footholds, CoM path)
            self.decorate(self.r.scene)
          im = Image.fromarray(self.r.render())
          dr = ImageDraw.Draw(im)
          z = rb.corners(foot)[:, 2].min() if foot is not None else 0.0
          dr.rectangle((0, 0, im.width, 30), fill=(0, 0, 0))
          dr.text((8, 7), f"{label}  {name}   foot {1000 * z:4.0f} mm   trunk x {1000 * d.qpos[0]:+.0f} mm",
                  fill=(255, 255, 255), font_size=15)
          for li, txt in LEG_LABEL.items():  # leg numbers at the feet: 1 left, 2 right, 3 tail
            pt = project(self.cam, rb.m, d.site_xpos[rb.sites[li]] + np.array([0, 0, 0.012]), im.width, im.height)
            if pt is not None:
              x0, y0 = pt
              dr.ellipse((x0 - 11, y0 - 11, x0 + 11, y0 + 11), fill=(255, 230, 0), outline=(0, 0, 0), width=2)
              dr.text((x0 - 5, y0 - 10), txt, fill=(0, 0, 0), font_size=18)
          dr.text((8, im.height - 24), "1 = left leg   2 = right leg   3 = tail (rear)", fill=(255, 255, 255), font_size=15)
          self.frames.append(np.asarray(im))
      errs.append(self.ctrl_of(xs[-1]) - np.array([d.qpos[7 + j] for j in self.act_j]))
      hmax.append(h)
      prev = pts[-1]
    return errs, hmax


def play_ilc(sim, segs, tries, label):
  saved = sim.state()
  offsets = [np.zeros(sim.rb.m.nu) for _ in segs]
  for _ in range(tries):
    errs, _ = sim.play(segs, offsets, "", record=False)
    sim.restore(saved)
    offsets = [o + e for o, e in zip(offsets, errs)]
  return sim.play(segs, offsets, label, record=True)


def sim_xP(sim):
  d = sim.rb.d
  mujoco.mj_forward(sim.rb.m, d)
  return x_from_sim(d), np.array([d.site_xpos[s].copy() for s in sim.rb.sites])


def unload_and_step(pl, sim, foot, args, fwd, label):
  """Shift the hips over the two stance feet until foot carries < UNLOAD of the weight
  (measured in the simulation, deeper shift each try), then from that real state one
  arc step to the target and a lean forward."""
  f = K.FEET.index(foot)
  stance = [i for i in range(3) if i != f]
  margin = args.margin
  log = []
  tilt0 = K.MAX_TILT
  if foot == "rear":  # the tail is hard to unload: let the trunk lean further forward
    K.MAX_TILT = np.radians(20.0)
  for k in range(4):
    x, P = sim_xP(sim)
    K.X_MIN, K.FORWARD_PULL = float(x[0]), args.forward_pull
    pl.P0 = P.copy()
    pl.set(pl.qpos(x))
    m0 = pl.margin(stance)
    K.MARGIN = margin
    shift = K.path(pl, x, f, stance, 8, margin_from=m0, margin_to=margin, foot_from=P[f], foot_to=P[f])
    play_ilc(sim, [(f"{foot}: shift weight onto the other two (margin {1000 * margin:.0f} mm)", shift, f)],
             args.tries, label)
    load = sim.foot_load(f)
    log.append(f"{100 * load:.0f}%")
    if load < UNLOAD:
      break
    margin += 0.006
  K.X_MIN, K.FORWARD_PULL = None, 0.0
  K.MAX_TILT = tilt0
  x, P = sim_xP(sim)
  if HOLD_HEADING:
    tgt = nominal_target(pl, x, f, args.stride * fwd[:2])
  else:
    tgt = P[f] + args.stride * fwd
  centre = np.array([x[0] + args.stride * fwd[0], x[1] + args.stride * fwd[1], tgt[2]])
  tgt = tgt + INWARD * (centre - tgt)
  pl.P0 = P.copy()
  pl.set(pl.qpos(x))
  K.MARGIN = max(pl.margin(stance), 0.0)
  segs, x2, P2 = arc_step(pl, x, P, foot, tgt, args.lift, "lift up and step")
  segs = segs[1:]  # the shift is done already
  d = args.stride / 3 * fwd[:2]
  lean = SD.body_path(pl, x2, P2, d, 6, hold_yaw=HOLD_HEADING)
  segs.append((f"{foot}: lean forward", lean, None))
  _, h = play_ilc(sim, segs, args.tries, label)
  return log, h[0]


UNLOAD = 0.10


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", type=Path, required=True)
  ap.add_argument("--stride", type=float, default=0.03)
  ap.add_argument("--cycles", type=int, default=3)
  ap.add_argument("--lift", type=float, default=0.03)
  ap.add_argument("--curl", type=float, default=0.03)
  ap.add_argument("--mode", choices=("forward", "nominal", "tuck", "arc"), default="forward")
  ap.add_argument("--inward", type=float, default=0.0, help="arc mode: pull the target this share toward the trunk")
  ap.add_argument("--hold-heading", action="store_true", help="targets in the travel frame, trunk pulled back to y = 0")
  ap.add_argument("--no-pull", action="store_true",
                  help="with --hold-heading: let the trunk zigzag; no pull to the line after each step")
  ap.add_argument("--forward-pull", type=float, default=0.05,
                  help="unload shifts: reward for moving the trunk forward (they never move it back)")
  ap.add_argument("--unload", action="store_true",
                  help="arc steps: before each lift shift weight off the foot until it carries < 10% (measured)")
  ap.add_argument("--cycle-correct", type=float, default=0.0,
                  help="after each cycle shift next cycle's foot targets by -k * mean trunk y of the cycle")
  ap.add_argument("--margin", type=float, default=0.006, help="CoM margin before a lift (m)")
  ap.add_argument("--max-tilt", type=float, default=15.0)
  ap.add_argument("--tries", type=int, default=2, help="ILC tries per step before the recorded play")
  ap.add_argument("--out", type=Path, default=Path("logs/step_demo_cl"))
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  K.MAX_TILT = np.radians(args.max_tilt)
  K.MARGIN = args.margin
  np.random.seed(0)
  pl = K.Robot(args.model)        # planner (kinematics only)
  global NOMINAL, NOMINAL_Z, INWARD, HOLD_HEADING
  INWARD = args.inward
  HOLD_HEADING = args.hold_heading
  global PULL, LATERAL
  PULL = not args.no_pull
  NOMINAL = pl.P0[:, :2] - np.array([pl.q0[0], pl.q0[1]])  # SPIDER soles relative to the trunk
  NOMINAL_Z = pl.P0[:, 2].copy()
  sim = Sim(args.model, record=True)
  fwd = np.array([1.0, 0.0, 0.0])
  x0 = sim.rb.d.qpos[0]
  fallen = False
  for cyc in range(args.cycles):
    if fallen:
      break
    ys = []
    for foot in ORDER:
      d = sim.rb.d
      if args.unload:
        try:
          loads, hh = unload_and_step(pl, sim, foot, args, fwd, f"cycle {cyc + 1}")
        except Exception as e:  # noqa: BLE001
          print(f"plan failed: {e}")
          break
        tilt = np.degrees(np.arccos(np.clip(d.xmat[sim.rb.m.body("trunk_base").id][8], -1, 1)))
        print(f"cycle {cyc + 1} {foot:5s}: load on the foot before lifting {' -> '.join(loads)}, step height {1000 * hh:.0f} mm, "
              f"trunk x {1000 * (d.qpos[0] - x0):+.0f} mm, y {1000 * d.qpos[1]:+.0f} mm, tilt {tilt:.1f} deg", flush=True)
        ys.append(d.qpos[1])
        if tilt > 45:
          print("fell")
          fallen = True
          break
        continue
      mujoco.mj_forward(sim.rb.m, d)
      x = x_from_sim(d)
      P = np.array([d.site_xpos[s].copy() for s in sim.rb.sites])
      try:
        segs = plan_step(pl, x, P, foot, args.stride, args.lift, args.curl, fwd, args.mode)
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
      ups = [f"{n.split(': ')[1]} {1000 * hh:.0f}" for (n, _, ft), hh in zip(segs, h) if ft is not None and "shift" not in n and "put down" not in n]
      print(f"cycle {cyc + 1} {foot:5s}: foot up (mm) " + ", ".join(ups) + ", "
            f"trunk x {1000 * (d.qpos[0] - x0):+.0f} mm, y {1000 * d.qpos[1]:+.0f} mm, tilt {tilt:.1f} deg", flush=True)
      ys.append(d.qpos[1])
      if tilt > 45:
        print("fell")
        fallen = True
        break
    if args.cycle_correct > 0 and ys:  # the zigzag is free; only its mean is steered back to the line
      LATERAL = -args.cycle_correct * float(np.mean(ys))
      print(f"cycle {cyc + 1}: mean trunk y {1000 * np.mean(ys):+.0f} mm -> foot targets offset {1000 * LATERAL:+.0f} mm", flush=True)
  mp4 = args.out / "step_cl.mp4"
  imageio.mimwrite(mp4, sim.frames, fps=50, macro_block_size=1)
  print(f"video {mp4}")


if __name__ == "__main__":
  main()
