"""Scripted reach: hand-computed key poses played on the servos, no learning.

For each foot (left, right, rear) the key poses are found by optimisation with
the other two feet held where the SPIDER stance puts them:
  shift   all feet down, whole-body CoM inside the support polygon of the two
          stance feet (the two plates / plate + rear tip) with a margin
  lift    same, the named foot 3 cm up
  reach   the named foot moved along a direction (out / ccw / cw around the
          body) as far as the CoM margin allows, 3 cm up
  place   that foot down at the reached spot
then back the same way. Every pose keeps the trunk within 10 deg of level and
at least 8.5 cm up, and respects joint limits.

The sequence is then played in plain MuJoCo with the XML position servos
(kp 3, 0.98 Nm), poses blended with a smoothstep over 1 s each, to see whether
the robot really stays balanced: the video prints the phase, the CoM margin
inside the support polygon and which feet touch.

    uv run python scripts/reach_keyframes.py [--out DIR] [--dirs out,ccw,cw]

Writes DIR/reach_keyframes.json and DIR/reach_scripted.mp4.
"""

import argparse
import json
from pathlib import Path

import imageio
import mujoco
import numpy as np
from scipy.optimize import minimize

from mjlab_tripod.robot import MODEL_DIR  # noqa: E402  (the released model the training uses)

MODEL = MODEL_DIR / "scene.xml"
FEET = ("left", "right", "rear")
OUT = {"left": (0.45, 0.89), "right": (0.45, -0.89), "rear": (-1.0, 0.0)}
LIFT_Z = 0.03          # m, lifted foot height
MARGIN = 0.006         # m, CoM inside the support polygon
MAX_TILT = np.radians(10.0)
MIN_Z = 0.085


def direction(foot, name):
  ox, oy = OUT[foot]
  return {"out": (ox, oy), "ccw": (-oy, ox), "cw": (oy, -ox)}[name]


class Robot:
  def __init__(self):
    self.m = mujoco.MjModel.from_xml_path(str(MODEL))
    for g in range(self.m.ngeom):  # self-collision on, as in training
      if self.m.geom(g).name.endswith("_collision"):
        self.m.geom_contype[g] = 1
        self.m.geom_conaffinity[g] = 1
    self.d = mujoco.MjData(self.m)
    self.q0 = self.m.key("SPIDER").qpos.copy()
    self.sites = [self.m.site(f"{f}_sole").id for f in FEET]
    self.plates = [self.m.geom(f"{f}_foot_collision").id for f in ("left", "right")]
    self.rear_geom = self.m.geom("rear_foot_collision").id
    self.lo = self.m.jnt_range[1:, 0] * 0.95
    self.hi = self.m.jnt_range[1:, 1] * 0.95
    self.set(self.q0)
    self.P0 = self.soles()

  def set(self, q):
    self.d.qpos[:] = q
    mujoco.mj_kinematics(self.m, self.d)
    mujoco.mj_comPos(self.m, self.d)

  def soles(self):
    return np.array([self.d.site_xpos[s].copy() for s in self.sites])

  def com(self):
    return self.d.subtree_com[1].copy()

  def contact_points(self, foot):
    """Ground contact outline (xy) of one foot: plate corners or the rear tip."""
    if foot == 2:
      return self.d.geom_xpos[self.rear_geom][None, :2].copy()
    g = self.plates[foot]
    size = self.m.geom_size[g]
    R = self.d.geom_xmat[g].reshape(3, 3)
    c = self.d.geom_xpos[g]
    pts = [c + R @ np.array([sx * size[0], sy * size[1], -size[2]]) for sx in (-1, 1) for sy in (-1, 1)]
    return np.array(pts)[:, :2]

  def margin(self, stance):
    """Signed distance of the CoM (xy) inside the convex hull of the stance feet."""
    pts = np.vstack([self.contact_points(f) for f in stance])
    return polygon_margin(self.com()[:2], pts)

  def qpos(self, x):
    q = self.q0.copy()
    q[0:3] = x[0:3]
    rv = x[3:6]
    ang = np.linalg.norm(rv)
    quat = np.array([1.0, 0, 0, 0])
    if ang > 1e-9:
      mujoco.mju_axisAngle2Quat(quat, rv / ang, ang)
    q[3:7] = quat
    q[7:] = x[6:]
    return q


def polygon_margin(p, pts):
  from scipy.spatial import ConvexHull
  if len(pts) < 3:
    a, b = pts[0], pts[-1]
    return -np.linalg.norm(p - a) if len(pts) == 1 else -seg_dist(p, a, b)
  hull = ConvexHull(pts)
  # hull.equations: n.x + c <= 0 inside
  d = hull.equations[:, :2] @ p + hull.equations[:, 2]
  return -d.max()


def seg_dist(p, a, b):
  ab = b - a
  t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
  return np.linalg.norm(p - (a + t * ab))


def solve(rb, x_init, foot, target_xyz, stance, min_margin, w_change=0.5, x_ref=None):
  """Joint pose with stance feet fixed, `foot` at target_xyz (or fixed if None)."""
  others = [i for i in range(3) if i != foot]
  x_ref = x_init if x_ref is None else x_ref

  def cost(x):
    rb.set(rb.qpos(x))
    P = rb.soles()
    c = 3000 * np.sum((P[others] - rb.P0[others]) ** 2)
    if target_xyz is not None:
      c += 3000 * np.sum((P[foot] - target_xyz) ** 2)
    m = rb.margin(stance)
    c += 3000 * max(0.0, min_margin - m) ** 2
    c += 50 * max(0.0, np.linalg.norm(x[3:6]) - MAX_TILT) ** 2
    c += 3000 * max(0.0, MIN_Z - x[2]) ** 2
    c += w_change * 1e-3 * np.sum((x[6:] - x_ref[6:]) ** 2)  # stay close: smooth motion
    return c - 0.2 * m

  bounds = [(None, None)] * 3 + [(-0.6, 0.6)] * 3 + list(zip(rb.lo, rb.hi))
  best = None
  for k in range(2):
    x0 = x_init.copy()
    if k:
      x0[6:] = np.clip(x0[6:] + np.random.randn(14) * 0.15, rb.lo, rb.hi)
    r = minimize(cost, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 4000})
    if best is None or r.fun < best.fun:
      best = r
  return best.x


def report(rb, x, foot, stance):
  rb.set(rb.qpos(x))
  P = rb.soles()
  others = [i for i in range(3) if i != foot]
  return dict(margin_mm=1000 * rb.margin(stance),
              stance_err_mm=1000 * float(np.abs(P[others] - rb.P0[others]).max()),
              foot_xyz=P[foot].round(4).tolist(), tilt_deg=float(np.degrees(np.linalg.norm(x[3:6]))),
              trunk_z=float(x[2]))


def keyframes(rb, dirs):
  x_spider = np.concatenate([rb.q0[0:3], [1e-6, 0, 0], rb.q0[7:]])
  seq = [("stand", x_spider, None)]
  for f, foot in enumerate(FEET):
    stance = [i for i in range(3) if i != f]
    xs = solve(rb, x_spider, f, rb.P0[f], stance, MARGIN)                    # shift, all down
    lift = rb.P0[f] + np.array([0, 0, LIFT_Z])
    xl = solve(rb, xs, f, lift, stance, MARGIN, x_ref=xs)                    # lift
    seq += [(f"{foot}: shift", xs, f), (f"{foot}: lift", xl, f)]
    for dname in dirs:
      dv = np.array([*direction(foot, dname), 0.0])
      best = None
      for dist in (0.10, 0.08, 0.06, 0.04, 0.02):                          # farthest that keeps the margin
        xr = solve(rb, xl, f, lift + dist * dv, stance, MARGIN, x_ref=xl)
        r = report(rb, xr, f, stance)
        reached = float(np.dot(np.array(r["foot_xyz"][:2]) - rb.P0[f][:2], dv[:2]))
        if r["margin_mm"] >= 0.8 * 1000 * MARGIN and r["stance_err_mm"] < 2.0 and abs(r["foot_xyz"][2] - lift[2]) < 0.005:
          best = (xr, reached)
          break
      if best is None:
        continue
      xr, reached = best
      down = rb.P0[f] + reached * dv
      xp = solve(rb, xr, f, down, stance, MARGIN, x_ref=xr)                  # place
      seq += [(f"{foot}: reach {dname} {100 * reached:.1f} cm", xr, f), (f"{foot}: place {dname}", xp, f),
              (f"{foot}: lift back", xr, f), (f"{foot}: return", xl, f)]
    seq += [(f"{foot}: down", xs, f), ("stand", x_spider, None)]
  return seq


def play(rb, seq, mp4, seconds=1.0, hold=0.3):
  from PIL import Image, ImageDraw
  m, d = rb.m, rb.d
  mujoco.mj_resetData(m, d)
  d.qpos[:] = rb.q0
  d.qpos[2] += 0.003
  act = {m.actuator(a).name: a for a in range(m.nu)}
  jadr = [m.jnt_qposadr[m.actuator(a).trnid[0]] for a in range(m.nu)]
  jidx = {m.joint(j).name: j - 1 for j in range(1, m.njnt)}
  ctrl_of = lambda x: np.array([x[6 + jidx[m.actuator(a).name]] for a in range(m.nu)])
  d.ctrl[:] = ctrl_of(seq[0][1])
  mujoco.mj_forward(m, d)
  r = mujoco.Renderer(m, 480, 640)
  cam = mujoco.MjvCamera()
  cam.distance, cam.azimuth, cam.elevation = 0.6, 140, -35
  trunk = m.body("trunk_base").id
  frames, log = [], []
  fps, sub = 50, int(round(1 / (50 * m.opt.timestep)))
  prev = ctrl_of(seq[0][1])
  for name, x, foot in seq:
    tgt = ctrl_of(x)
    stance = [i for i in range(3) if i != foot] if foot is not None else [0, 1, 2]
    n = int((seconds + hold) * fps)
    worst = 1e9
    for k in range(n):
      s = min(1.0, k / (seconds * fps))
      s = s * s * (3 - 2 * s)
      d.ctrl[:] = prev + s * (tgt - prev)
      for _ in range(sub):
        mujoco.mj_step(m, d)
      mujoco.mj_comPos(m, d)
      mar = rb.margin(stance)
      worst = min(worst, mar)
      touching = []
      for i in range(d.ncon):
        c = d.contact[i]
        for f, g in enumerate((*rb.plates, rb.rear_geom)):
          if g in (c.geom1, c.geom2) and FEET[f] not in touching:
            touching.append(FEET[f])
      cam.lookat[:] = d.xpos[trunk]
      r.update_scene(d, cam)
      im = Image.fromarray(r.render())
      dr = ImageDraw.Draw(im)
      zax = d.xmat[trunk].reshape(3, 3)[:, 2]
      tilt = np.degrees(np.arccos(np.clip(zax[2], -1, 1)))
      dr.rectangle((0, 0, im.width, 50), fill=(0, 0, 0))
      dr.multiline_text((8, 5), f"{name}\nCoM margin {1000 * mar:+5.1f} mm   on ground: {', '.join(touching) or '-'}   "
                        f"trunk tilt {tilt:4.1f} deg", fill=(255, 255, 255), spacing=5, font_size=14)
      frames.append(np.asarray(im))
    prev = tgt
    log.append((name, 1000 * worst, tilt))
  imageio.mimwrite(mp4, frames, fps=fps, macro_block_size=1)
  return log


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", type=Path, default=Path("logs/reach_scripted"))
  ap.add_argument("--dirs", default="out,ccw,cw")
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  np.random.seed(0)
  rb = Robot()
  seq = keyframes(rb, args.dirs.split(","))
  rows = []
  for name, x, foot in seq:
    stance = [i for i in range(3) if i != foot] if foot is not None else [0, 1, 2]
    rows.append({"phase": name, "foot": None if foot is None else FEET[foot], "x": x.tolist(),
                 **report(rb, x, foot if foot is not None else 0, stance)})
    print(f"{name:28s} margin {rows[-1]['margin_mm']:+5.1f} mm  stance err {rows[-1]['stance_err_mm']:4.1f} mm  "
          f"tilt {rows[-1]['tilt_deg']:4.1f}  z {rows[-1]['trunk_z']:.3f}")
  (args.out / "reach_keyframes.json").write_text(json.dumps(rows, indent=1))
  log = play(rb, seq, args.out / "reach_scripted.mp4")
  print("\nplayed on the servos (worst CoM margin per phase, final trunk tilt):")
  for name, worst, tilt in log:
    print(f"  {name:28s} worst margin {worst:+6.1f} mm  tilt {tilt:4.1f} deg")
  print(f"\nvideo {args.out / 'reach_scripted.mp4'}")


if __name__ == "__main__":
  main()
