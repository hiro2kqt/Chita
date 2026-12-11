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
CLEAR_SLACK = 0.01
X_MIN = None           # lower bound on trunk x during a solve (walking), or None
FORWARD_PULL = 0.0     # small reward for trunk x (walking: shift forward when free to)     # m, a lifted foot's lowest corner may sit this much below LIFT_Z
MARGIN = 0.006         # m, CoM inside the support polygon
MAX_TILT = np.radians(10.0)
MIN_Z = 0.085


def direction(foot, name):
  ox, oy = OUT[foot]
  return {"out": (ox, oy), "ccw": (-oy, ox), "cw": (oy, -ox)}[name]


class Robot:
  def __init__(self, model=MODEL):
    self.m = mujoco.MjModel.from_xml_path(str(model))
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
    self.nj = self.m.nq - 7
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

  def foot_geom(self, foot):
    return self.plates[foot] if foot < 2 else self.rear_geom

  def corners(self, foot):
    """Bottom corners (xyz) of a box foot, or the bottom point of a sphere foot."""
    g = self.foot_geom(foot)
    if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
      return (self.d.geom_xpos[g] - np.array([0, 0, self.m.geom_size[g][0]]))[None]
    size = self.m.geom_size[g]
    R = self.d.geom_xmat[g].reshape(3, 3)
    c = self.d.geom_xpos[g]
    return np.array([c + R @ np.array([sx * size[0], sy * size[1], -size[2]]) for sx in (-1, 1) for sy in (-1, 1)])

  def contact_points(self, foot):
    """Ground contact outline (xy) of one foot: box corners or the sphere's bottom."""
    return self.corners(foot)[:, :2].copy()

  def _unused(self, foot):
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


def solve(rb, x_init, foot, target_xyz, stance, min_margin, w_change=0.5, x_ref=None,
          maximize=True, restarts=2):
  """Joint pose with stance feet fixed, `foot` at target_xyz (or fixed if None)."""
  others = [i for i in range(3) if i != foot]
  x_ref = x_init if x_ref is None else x_ref

  def cost(x):
    rb.set(rb.qpos(x))
    P = rb.soles()
    c = 3000 * np.sum((P[others] - rb.P0[others]) ** 2)
    if target_xyz is not None:
      c += 3000 * np.sum((P[foot] - target_xyz) ** 2)
      # Every corner of the moving foot clear of the floor: lifted, no corner below
      # target height - CLEAR_SLACK (a free foot used to hang tilted with a corner
      # 3 mm off the floor and stayed on it); placed (target ~0), flat on it.
      z = rb.corners(foot)[:, 2]
      if target_xyz[2] > 0.005:
        c += 3000 * np.sum(np.clip(target_xyz[2] - CLEAR_SLACK - z, 0.0, None) ** 2)
      else:
        c += 3000 * np.sum((z - target_xyz[2]) ** 2)
    m = rb.margin(stance)
    c += 3000 * max(0.0, min_margin - m) ** 2
    c += 50 * max(0.0, np.linalg.norm(x[3:6]) - MAX_TILT) ** 2
    c += 3000 * max(0.0, MIN_Z - x[2]) ** 2
    if X_MIN is not None:  # the trunk may not move back (walking: a shift must not undo progress)
      c += 3000 * max(0.0, X_MIN - x[0]) ** 2
    c -= FORWARD_PULL * x[0]
    for i in others:  # stance feet flat on the ground (plates, T bar)
      c += 3000 * np.sum(rb.corners(i)[:, 2] ** 2)
    c += w_change * 1e-3 * np.sum((x[6:] - x_ref[6:]) ** 2)  # stay close: smooth motion
    return c - (0.2 * m if maximize else 0.0)

  bounds = [(None, None)] * 3 + [(-0.6, 0.6)] * 3 + list(zip(rb.lo, rb.hi))
  best = None
  for k in range(restarts):
    x0 = x_init.copy()
    if k:
      x0[6:] = np.clip(x0[6:] + np.random.randn(rb.nj) * 0.15, rb.lo, rb.hi)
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


def path(rb, x_from, foot, stance, steps, margin_from=None, margin_to=None,
         foot_from=None, foot_to=None):
  """Waypoints from x_from: the CoM margin and/or the moving foot's target are ramped
  linearly, each pose solved from the previous one with a strong stay-close term,
  so the stance feet stay planted between key poses (joint-space blending of two
  far-apart key poses swept the feet and tipped the robot over)."""
  xs, x = [], x_from
  for i in range(1, steps + 1):
    k = i / steps
    mm = MARGIN if margin_from is None else margin_from + k * (margin_to - margin_from)
    tgt = None if foot_from is None else foot_from + k * (foot_to - foot_from)
    x = solve(rb, x, foot, tgt, stance, mm, w_change=200.0, x_ref=x, maximize=False, restarts=1)
    xs.append(x)
  return xs


def keyframes(rb, dirs, feet=(0, 1, 2)):
  """Segments (name, waypoints, foot), each played over a fixed time."""
  x_spider = np.concatenate([rb.q0[0:3], [1e-6, 0, 0], rb.q0[7:]])
  seq = [("stand", [x_spider], None)]
  for f, foot in enumerate(FEET):
    if f not in feet:
      continue
    stance = [i for i in range(3) if i != f]
    rb.set(rb.qpos(x_spider))
    m0 = rb.margin(stance)
    shift = path(rb, x_spider, f, stance, 12, margin_from=m0, margin_to=MARGIN,
                 foot_from=rb.P0[f], foot_to=rb.P0[f])
    lift_pt = rb.P0[f] + np.array([0, 0, LIFT_Z])
    lift = path(rb, shift[-1], f, stance, 6, foot_from=rb.P0[f], foot_to=lift_pt)
    seq += [(f"{foot}: shift", shift, f), (f"{foot}: lift", lift, f)]
    print(f"{foot}: shift and lift done", flush=True)
    for dname in dirs:
      dv = np.array([*direction(foot, dname), 0.0])
      best = None
      for dist in (0.10, 0.07, 0.04, 0.02):                                # farthest that keeps the margin
        xr = solve(rb, lift[-1], f, lift_pt + dist * dv, stance, MARGIN, x_ref=lift[-1])
        r = report(rb, xr, f, stance)
        reached = float(np.dot(np.array(r["foot_xyz"][:2]) - rb.P0[f][:2], dv[:2]))
        if r["margin_mm"] >= 0.8 * 1000 * MARGIN and r["stance_err_mm"] < 2.0 and abs(r["foot_xyz"][2] - lift_pt[2]) < 0.005:
          best = reached
          break
      if best is None:
        continue
      reach = path(rb, lift[-1], f, stance, 10, foot_from=lift_pt, foot_to=lift_pt + best * dv)
      place = path(rb, reach[-1], f, stance, 6, foot_from=lift_pt + best * dv, foot_to=rb.P0[f] + best * dv)
      print(f"{foot}: reach {dname} {100 * best:.1f} cm done", flush=True)
      seq += [(f"{foot}: reach {dname} {100 * best:.1f} cm", reach, f), (f"{foot}: place {dname}", place, f),
              (f"{foot}: lift back", place[::-1][1:] + [reach[-1]], f), (f"{foot}: return", reach[::-1][1:] + [lift[-1]], f)]
    seq += [(f"{foot}: down", lift[::-1][1:] + [shift[-1]], f), (f"{foot}: unshift", shift[::-1][1:] + [x_spider], f)]
  return seq


def play(rb, seq, mp4, seconds=1.5, hold=0.3, face_foot=False):
  from PIL import Image, ImageDraw
  m, d = rb.m, rb.d
  mujoco.mj_resetData(m, d)
  d.qpos[:] = rb.q0
  d.qpos[2] += 0.003
  act = {m.actuator(a).name: a for a in range(m.nu)}
  jadr = [m.jnt_qposadr[m.actuator(a).trnid[0]] for a in range(m.nu)]
  jidx = {m.joint(j).name: j - 1 for j in range(1, m.njnt)}
  ctrl_of = lambda x: np.array([x[6 + jidx[m.actuator(a).name]] for a in range(m.nu)])
  d.ctrl[:] = ctrl_of(seq[0][1][-1])
  mujoco.mj_forward(m, d)
  r = mujoco.Renderer(m, 480, 640)
  cam = mujoco.MjvCamera()
  cam.distance, cam.azimuth, cam.elevation = 0.6, 140, -35
  trunk = m.body("trunk_base").id
  frames, log = [], []
  fps, sub = 50, int(round(1 / (50 * m.opt.timestep)))
  prev = ctrl_of(seq[0][1][-1])
  for name, xs, foot in seq:
    if face_foot and foot is not None:  # camera outside the named foot, looking at the robot
      ox, oy = OUT[FEET[foot]]
      cam.azimuth = np.degrees(np.arctan2(oy, ox)) + 180.0
    pts = np.array([prev] + [ctrl_of(x) for x in xs])
    stance = [i for i in range(3) if i != foot] if foot is not None else [0, 1, 2]
    n = int((seconds + hold) * fps)
    worst = 1e9
    for k in range(n):
      s = min(1.0, k / (seconds * fps))
      s = s * s * (3 - 2 * s)
      u = s * (len(pts) - 1)
      i0 = min(int(u), len(pts) - 2)
      d.ctrl[:] = pts[i0] + (u - i0) * (pts[i0 + 1] - pts[i0])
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
    prev = pts[-1]
    log.append((name, 1000 * worst, tilt))
  imageio.mimwrite(mp4, frames, fps=fps, macro_block_size=1)
  return log


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", type=Path, default=Path("logs/reach_scripted"))
  ap.add_argument("--dirs", default="out,ccw,cw")
  ap.add_argument("--model", type=Path, default=MODEL)
  ap.add_argument("--lift", type=float, default=0.03, help="lifted foot height (m)")
  ap.add_argument("--feet", default="left,right,rear", help="which feet (one job per foot runs faster)")
  ap.add_argument("--max-tilt", type=float, default=10.0, help="trunk tilt limit (deg)")
  ap.add_argument("--play-json", type=Path, help="only replay this reach_keyframes.json (no optimisation)")
  ap.add_argument("--face-foot", action="store_true", help="camera turns to the foot being moved")
  args = ap.parse_args()
  globals()["LIFT_Z"] = args.lift
  globals()["MAX_TILT"] = np.radians(args.max_tilt)
  args.out.mkdir(parents=True, exist_ok=True)
  np.random.seed(0)
  rb = Robot(args.model)
  if args.play_json:
    data = json.loads(args.play_json.read_text())
    keep = [FEET.index(f) for f in args.feet.split(",")]
    seq = [(r["phase"], [np.array(w) for w in r["waypoints"]], None if r["foot"] is None else FEET.index(r["foot"]))
           for r in data["segments"]]
    seq = [s for s in seq if s[2] is None or s[2] in keep]
    mp4 = args.out / f"replay_{'_'.join(args.feet.split(','))}.mp4"
    play(rb, seq, mp4, face_foot=args.face_foot)
    print(f"video {mp4}")
    return
  seq = keyframes(rb, args.dirs.split(","), [FEET.index(f) for f in args.feet.split(",")])
  rows = []
  for name, xs, foot in seq:
    x = xs[-1]
    stance = [i for i in range(3) if i != foot] if foot is not None else [0, 1, 2]
    rows.append({"phase": name, "foot": None if foot is None else FEET[foot],
                 "waypoints": [w.tolist() for w in xs],
                 **report(rb, x, foot if foot is not None else 0, stance)})
    print(f"{name:28s} margin {rows[-1]['margin_mm']:+5.1f} mm  stance err {rows[-1]['stance_err_mm']:4.1f} mm  "
          f"tilt {rows[-1]['tilt_deg']:4.1f}  z {rows[-1]['trunk_z']:.3f}", flush=True)
  joint_names = [rb.m.joint(j).name for j in range(1, rb.m.njnt)]
  (args.out / "reach_keyframes.json").write_text(json.dumps(
    {"model": str(args.model), "lift_z": args.lift, "x_layout": "base xyz (3), base rotation vector (3), joints",
     "joint_names": joint_names, "segments": rows}, indent=1))
  log = play(rb, seq, args.out / "reach_scripted.mp4", face_foot=args.face_foot)
  print("\nplayed on the servos (worst CoM margin per phase, final trunk tilt):")
  for name, worst, tilt in log:
    print(f"  {name:28s} worst margin {worst:+6.1f} mm  tilt {tilt:4.1f} deg")
  print(f"\nvideo {args.out / 'reach_scripted.mp4'}")


if __name__ == "__main__":
  main()
