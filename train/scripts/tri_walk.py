"""Rolling-triangle crawl in MuJoCo: the continuous plan of tri_planner, run closed loop.

Per step, from the simulated state (real soles, real whole-body CoM):
  1. the reference body is advanced stride/3 along +x (heading held at 0);
  2. the swing foot is the one farthest from its SPIDER place around the next
     reference body, its target is that place;
  3. the CoM waypoint W is chosen on the shortest path through the safe regions
     (two-foot support, shrunk by the margin) of this step and the next two;
  4. move: the CoM glides from where it is toward W with three feet down; the
     foot lifts where the path enters the safe region (if the measured load on
     it is still >= 10 % the CoM goes a few mm deeper first);
  5. swing: the CoM keeps gliding to W while the foot follows an arc to its target.
Poses are solved by IK on the planner copy (stance soles fixed and flat, CoM xy
on the path, trunk height held, yaw toward 0), played on the position servos
with ILC replays from a saved state, and recorded with the planned footholds
(discs) and the CoM path (red: planned waypoints, pink: real) drawn on the floor.

    uv run python scripts/tri_walk.py --model .../scene.xml [--stride 0.06] [--steps 9] [--margin 0.008]
"""

import argparse
import sys
from pathlib import Path

import imageio
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).parent))
import reach_keyframes as K  # noqa: E402
import step_demo_cl as CL  # noqa: E402

FEET = K.FEET
COL = {0: (0.18, 0.44, 0.89, 0.8), 1: (0.07, 0.63, 0.48, 0.8), 2: (0.88, 0.07, 0.37, 0.8)}
UNLOAD = 0.10


def hull_margin(p, pts):
  h = ConvexHull(pts)
  return -max(h.equations[:, :2] @ p + h.equations[:, 2])


def safe_grid(pts, m, n=40):
  lo, hi = pts.min(0), pts.max(0)
  g = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n)), -1).reshape(-1, 2)
  h = ConvexHull(pts)
  ok = (g @ h.equations[:, :2].T + h.equations[:, 2]).max(1) <= -m
  return g[ok]


STANCE_W = 3000.0  # IK weight on the stance soles staying put (--stance-weight)
TRUNK_YAW = 0.0  # reference heading the IK turns the trunk to (--turn)
YAW_W = 0.0  # IK weight: swing foot yaw to the step direction (--foot-yaw-w); 0: free
HOLD_W = 0.0  # IK weight: planted feet keep their yaw (--hold-stance-yaw); 0: free
KNEE_W = 0.0  # IK weight: front swing knee turns toward the step (--knee-w); also enables KNEE_LIM
KNEE_LIM = 3e5  # hard-ish: knee never toward the trunk centre nor backward of the step direction


def foot_yaw(m, d, foot):
  """Yaw of the foot body's x axis (main feet: toe direction; rear: points backward at rest)."""
  R = d.xmat[m.body(f"{FEET[foot]}_foot").id].reshape(3, 3)
  return float(np.arctan2(R[1, 0], R[0, 0]))


def knee_inward(m, d, foot):
  """mm the knee sits toward the trunk centre from the hip-ankle line (horizontal); < 0 is outward."""
  n = FEET[foot]
  hip, knee, ank = (d.xpos[m.body(f"{n}_{b}").id] for b in ("thigh", "shank", "foot"))
  c = d.xpos[m.body("trunk_base").id]
  inward = (c - hip)[:2] / max(1e-9, np.linalg.norm((c - hip)[:2]))
  return 1000 * float(np.dot((knee - (hip + ank) / 2)[:2], inward))


def knee_vec(m, d, foot):
  """Horizontal offset (m) of the knee from the hip-ankle line: the way the bent knee points."""
  n = FEET[foot]
  hip, knee, ank = (d.xpos[m.body(f"{n}_{b}").id] for b in ("thigh", "shank", "foot"))
  u = ank - hip
  u = u / max(1e-9, np.linalg.norm(u))
  off = (knee - hip) - np.dot(knee - hip, u) * u
  return off[:2]


def inward_dir(m, d, foot):
  hip = d.xpos[m.body(f"{FEET[foot]}_thigh").id]
  v = (d.xpos[m.body("trunk_base").id] - hip)[:2]
  return v / max(1e-9, np.linalg.norm(v))


def wrap(a):
  return (a + np.pi) % (2 * np.pi) - np.pi


def ik(pl, x_init, P, swing, swing_tgt, com_xy, z0, yaw_hold=None, yaw_swing=None, knee_dir=None):
  """Pose with stance soles at P, swing sole at swing_tgt (None: planted at P), CoM xy on com_xy."""
  stance = [i for i in range(3) if i != swing]
  ref = x_init.copy()
  tgt = P[swing] if swing_tgt is None else swing_tgt

  def cost(x):
    pl.set(pl.qpos(x))
    S = pl.soles()
    c = STANCE_W * np.sum((S[stance] - P[stance]) ** 2) + 3000 * np.sum((S[swing] - tgt) ** 2)
    for i in stance:
      c += 3000 * np.sum(pl.corners(i)[:, 2] ** 2)
    z = pl.corners(swing)[:, 2]
    if tgt[2] - P[swing][2] > 0.004:  # lifted: every corner clear of the floor
      c += 3000 * np.sum(np.clip(tgt[2] - P[swing][2] - K.CLEAR_SLACK - z, 0, None) ** 2)
    else:
      c += 3000 * np.sum(z ** 2)
    c += 3000 * np.sum((pl.com()[:2] - com_xy) ** 2)
    c += 300 * (x[2] - z0) ** 2
    c += 50 * max(0.0, np.linalg.norm(x[3:5]) - K.MAX_TILT) ** 2  # tilt only (yaw is free to turn)
    c += 20.0 * (x[5] - TRUNK_YAW) ** 2  # trunk heading follows the reference heading
    c += 200e-3 * np.sum((x[6:] - ref[6:]) ** 2)
    if HOLD_W > 0 and yaw_hold:  # planted feet keep their yaw (no pivoting in place)
      for i, yt in yaw_hold.items():
        c += HOLD_W * wrap(foot_yaw(pl.m, pl.d, i) - yt) ** 2
    if YAW_W > 0 and yaw_swing:  # swing foot yaw to the step direction
      for i, yt in yaw_swing.items():
        c += YAW_W * wrap(foot_yaw(pl.m, pl.d, i) - yt) ** 2
    if KNEE_W > 0 and knee_dir:  # front swing knee: soft pull toward the step, hard limits
      for i, dirn in knee_dir.items():
        v = knee_vec(pl.m, pl.d, i)
        nv = np.linalg.norm(v)
        if nv > 1e-4:
          c += KNEE_W * (1 - np.dot(v / nv, dirn))
        c += KNEE_LIM * max(0.0, np.dot(v, inward_dir(pl.m, pl.d, i))) ** 2  # not toward the trunk
        c += KNEE_LIM * max(0.0, -np.dot(v, dirn)) ** 2  # not backward of the step
    return c

  bounds = [(None, None)] * 3 + [(-0.6, 0.6)] * 2 + [(None, None)] + list(zip(pl.lo, pl.hi))  # yaw unbounded (turning)
  x = minimize(cost, x_init, method="L-BFGS-B", bounds=bounds, options={"maxiter": 4000}).x
  pl.set(pl.qpos(x))
  return x, float(np.linalg.norm(pl.com()[:2] - com_xy))


class Walker:
  def __init__(self, args):
    self.a = args
    self.pl = K.Robot(args.model)
    self.sim = CL.Sim(args.model, record=True)
    self.sim.decorate = self.decorate
    if args.rubber > 0:  # rubber pad under every sole: more grip, torsional friction (condim 4)
      for m in (self.pl.m, self.sim.rb.m):
        for g in ("left_foot_collision", "right_foot_collision", "rear_foot_collision"):
          i = m.geom(g).id
          m.geom_friction[i] = [args.rubber, args.torsion, 0.002]
          m.geom_condim[i] = 4
    if args.impratio > 1:  # elliptic friction cone, stiffer friction: stance feet creep less
      for m in (self.pl.m, self.sim.rb.m):
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        m.opt.impratio = args.impratio
    self.sim.cam.distance, self.sim.cam.elevation = 0.8, args.cam_elev
    if args.cam_az is not None:
      self.sim.cam.azimuth = args.cam_az
    if args.cam_fixed:  # still camera aimed at start + (dx, dy), whole path in view
      dx, dy = (float(v) for v in args.cam_fixed.split(","))
      q = self.sim.rb.d.qpos
      self.sim.fixed_lookat = np.array([q[0] + dx, q[1] + dy, 0.03])
      self.sim.cam.distance = args.cam_dist
    self.nom = self.pl.P0[:, :2] - self.pl.q0[0:2]   # SPIDER soles around the trunk
    self.ref = self.sim.rb.d.qpos[0:2].copy()
    self.psi = 0.0  # heading this step plans with (rad)
    self.psi_plan = 0.0  # planned heading, turned by --turn per cycle
    self.k = 0
    self.legs = [(float(d), int(n)) for d, n in (p.split(":") for p in args.legs.split(","))] if args.legs else []
    self.start_xy = self.sim.rb.d.subtree_com[1][:2].copy()
    self.yaw_total, self.yaw_prev = 0.0, 0.0
    self.z0 = self.sim.rb.d.qpos[2]
    self.targets = []                                  # (foot, xy) planned footholds
    self.plan_com = []                                 # planned CoM waypoints
    self.trail = []                                    # real CoM
    self.n_frames = 0
    x0 = np.concatenate([self.sim.rb.q0[0:3], [0, 0, 0], self.sim.rb.q0[7:]])
    self.export = [{"phase": "stand", "kind": "move", "foot": None, "up": False, "secs": 0.5,
                    "waypoints": [np.round(x0, 5).tolist()]}]

  # ---- planning ------------------------------------------------------------
  def outlines(self, x, P):
    self.pl.set(self.pl.qpos(x))
    out = [self.pl.contact_points(f) for f in range(3)]
    # the ankles are servos (kp 3): a plate tips about an edge long before it carries the
    # weight there, so the usable support is smaller than the plate; shrink to the centre
    k = self.a.outline_scale
    return [o.mean(0) + k * (o - o.mean(0)) for o in out]

  def rot(self, psi):
    c, s_ = np.cos(psi), np.sin(psi)
    return np.array([[c, -s_], [s_, c]])

  def walk_dir(self, k):
    """Travel direction (deg, relative to the body) for step k: --dir, or the --legs plan."""
    if not self.legs:
      return self.a.dir
    n = 0
    for d, steps in self.legs:
      n += steps
      if k < n:
        return d
    return self.legs[-1][0]

  def advance(self, ref, psi, k=None):
    """One step of the SE(2) reference (2D planner): turn by turn/3, then move stride/3 along the
    travel direction (body heading + --dir: sideways or backward without turning the body)."""
    k = self.k if k is None else k
    psi = psi + np.radians(self.a.turn) / 3
    return ref + self.rot(psi + np.radians(self.walk_dir(k))) @ np.array([self.a.stride / 3, 0.0]), psi

  def next_step(self, P, ref, psi=None):
    psi = self.psi if psi is None else psi
    want = ref + self.nom @ self.rot(psi).T  # nominal places turned with the reference heading
    dist = np.linalg.norm(P[:, :2] - want, axis=1)
    dist[2] += 1e-4  # ties: tail first
    f = int(np.argmax(dist))
    return f, want[f]

  def waypoint(self, com, P, out, ref, look=3, psi=0.0):
    """CoM waypoint of this step: shortest path through the next `look` safe regions."""
    feet = P[:, :2].copy()
    outl = [o.copy() for o in out]
    regions, r, ps = [], ref.copy(), psi
    for j in range(look):
      r, ps = self.advance(r, ps, self.k + j)
      f, t = self.next_step(np.c_[feet, np.zeros(3)], r, ps)
      pts = np.vstack([outl[i] for i in range(3) if i != f])
      G = safe_grid(pts, self.a.margin)
      if not len(G):
        break
      regions.append(G)
      dps = np.radians(self.a.turn) / 3  # the stepping foot's outline turns with the reference
      cen = outl[f][:, :2].mean(0)
      outl[f] = outl[f].copy()
      outl[f][:, :2] = (outl[f][:, :2] - cen) @ self.rot(dps).T + t
      feet[f] = t
    W = [com.copy() for _ in regions]

    def near(G, a, b=None):
      c = np.linalg.norm(G - a, axis=1) + (np.linalg.norm(G - b, axis=1) if b is not None else 0)
      return G[np.argmin(c)]

    for it in range(8):
      for k, G in enumerate(regions):
        W[k] = near(G, com if k == 0 else W[k - 1], W[k + 1] if k + 1 < len(W) else None)
    return W[0], regions[0]

  # ---- drawing -------------------------------------------------------------
  def decorate(self, scn):
    d = self.sim.rb.d
    self.n_frames += 1
    if self.n_frames % 5 == 0:
      self.trail.append(d.subtree_com[1].copy())

    def add(type_, size, pos, rgba):
      if scn.ngeom >= scn.maxgeom:
        return
      g = scn.geoms[scn.ngeom]
      mujoco.mjv_initGeom(g, type_, np.array(size, float), np.array(pos, float), np.eye(3).ravel(), np.array(rgba, np.float32))
      scn.ngeom += 1

    for f, t in self.targets:
      add(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.012, 0.0005, 0], [t[0], t[1], 0.0006], COL[f])
    for w in self.plan_com:
      add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.004, 0, 0], [w[0], w[1], 0.002], (0.9, 0.05, 0.2, 1))
    if self.a.cam_fixed:  # still camera: the whole trunk path as a bold line (every 2nd sample)
      tr = self.trail[::2]
      for p0, p1 in zip(tr[:-1], tr[1:]):
        if scn.ngeom >= scn.maxgeom:
          break
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.array((0.95, 0.1, 0.45, 1), np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.004, np.r_[p0[:2], 0.003], np.r_[p1[:2], 0.003])
        scn.ngeom += 1
    else:
      for p in self.trail[-400:]:
        add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.0025, 0, 0], [p[0], p[1], 0.001], (1.0, 0.5, 0.75, 0.9))

  # ---- execution -----------------------------------------------------------
  def play(self, segs, seconds, label):
    for name, xs, foot in segs:  # reference for walk imitation (--export): planner poses, no ILC offsets
      kind = next((k for k in ("lift", "carry", "put down", "unload", "move") if f": {k}" in name), "move")
      self.export.append({"phase": name, "kind": {"put down": "down"}.get(kind, kind),
                          "foot": None if kind in ("move", "unload") else int(foot),
                          "up": kind in ("lift", "carry", "put down"), "secs": float(seconds),
                          "waypoints": [np.round(x, 5).tolist() for x in xs]})
    sim = self.sim
    saved = sim.state()
    offsets = [np.zeros(sim.rb.m.nu) for _ in segs]
    for _ in range(self.a.tries):
      errs, _ = sim.play(segs, offsets, "", record=False, seconds=seconds, hold=0.05)
      sim.restore(saved)
      offsets = [o + e for o, e in zip(offsets, errs)]
    fr = sim.frames
    sim.frames = None  # the ILC tries above draw nothing; this one is recorded
    sim.frames = fr
    return sim.play(segs, offsets, label, record=True, seconds=seconds, hold=0.05)

  def lift_plan(self, xs, f, P):
    """Planned (IK) height of the swing sole above its start, max over the swing poses."""
    h = 0.0
    for x in xs:
      self.pl.set(self.pl.qpos(x))
      h = max(h, self.pl.corners(f)[:, 2].min())
    return h

  def real_margin(self, stance):
    x, P = CL.sim_xP(self.sim)
    out = self.outlines(x, P)
    return 1000 * hull_margin(self.sim.rb.d.subtree_com[1][:2], np.vstack([out[i] for i in stance]))

  def tilt(self):
    d = self.sim.rb.d
    return np.degrees(np.arccos(np.clip(d.xmat[self.sim.rb.m.body("trunk_base").id][8], -1, 1)))

  def step(self, k):
    self.k = k
    a, pl, sim = self.a, self.pl, self.sim
    x, P = CL.sim_xP(sim)
    P_start = P.copy()
    yaw0 = [foot_yaw(sim.rb.m, sim.rb.d, i) for i in range(3)]  # held while planted
    com = sim.rb.d.subtree_com[1][:2].copy()
    ref0, psi0 = self.ref.copy(), self.psi_plan
    self.ref, self.psi_plan = self.advance(self.ref, self.psi_plan)
    self.psi = self.psi_plan
    if a.heading_fb:  # plan this step from the real trunk heading, steering back at most heading_fb deg
      lim = np.radians(a.heading_fb)
      err = (self.psi_plan - self.yaw_total + np.pi) % (2 * np.pi) - np.pi
      self.psi = self.yaw_total + np.clip(err, -lim, lim)
    global TRUNK_YAW
    TRUNK_YAW = self.psi
    f, t = self.next_step(P, self.ref)
    out = self.outlines(x, P)
    W, G = self.waypoint(com, P, out, ref0, psi=psi0)
    stance = [i for i in range(3) if i != f]
    pts = np.vstack([out[i] for i in stance])
    mg = a.tail_margin if f == 2 and a.tail_margin > 0 else a.margin  # margin before this lift
    if a.lift_margin is not None:  # sweep: real CoM margin required before the lift (the planner keeps --margin)
      mg = a.lift_margin
    K.MAX_TILT = np.radians(a.tail_tilt if f == 2 else a.max_tilt)
    # the waypoint must be reachable with three feet down: else the nearest safe point that is
    for q in [W] + list(G[np.argsort(np.linalg.norm(G - W, axis=1))][1:40:5]):
      _, e = ik(pl, x, P, f, None, q, self.z0)
      if e < 0.003:
        W = q
        break
    entry = com
    for s in np.linspace(0, 1, 60):
      q = com + s * (W - com)
      if hull_margin(q, pts) >= mg:
        entry = q
        break
    if a.pre_shift >= 0:  # fixed share of the shift to W done with three feet down, the rest during the swing
      entry = com + a.pre_shift * (W - com)
    tgt = np.array([t[0], t[1], P[f][2]])
    self.targets.append((f, tgt))
    self.plan_com += [entry, W]
    label = f"step {k + 1}: foot {f + 1}"
    # move: CoM toward the entry point, three feet down
    xs, xc, err = [], x, 0.0
    n = max(2, int(np.linalg.norm(entry - com) / 0.006))
    for i in range(1, n + 1):
      xc, e = ik(pl, xc, P, f, None, com + i / n * (entry - com), self.z0, yaw_hold=dict(enumerate(yaw0)))
      xs.append(xc)
      err = max(err, e)
    if not a.overlap and np.linalg.norm(entry - com) > 1e-3:
      self.play([(f"{label}: move the CoM, three feet down", xs, f)], 0.15 * n / a.speed, label)
    loads = [sim.foot_load(f)]
    self.dbg = [self.real_margin(stance)]
    deeper = entry
    for extra in ((0.004, 0.008, 0.012, 0.016, 0.02) if f == 2 else (0.004, 0.008, 0.012)):  # real CoM short of the margin (servo sag): go deeper
      if a.overlap or a.pre_shift >= 0 or self.dbg[-1] >= 1000 * mg:  # fixed pre-shift: no extra shift
        break
      Gd = safe_grid(pts, mg + extra)
      if not len(Gd):
        break
      deeper = Gd[np.argmin(np.linalg.norm(Gd - deeper, axis=1) + np.linalg.norm(Gd - W, axis=1))]
      x, P = CL.sim_xP(sim)
      zs = self.z0 - (0.01 if f == 2 and extra >= 0.008 else 0.0)  # tail: crouch to reach further
      xd, e = ik(pl, x, P, f, None, deeper, zs, yaw_hold=dict(enumerate(yaw0)))
      self.play([(f"{label}: unload foot {f + 1} (deeper)", [xd], f)], 0.5 / a.speed, label)
      loads.append(sim.foot_load(f))
      self.dbg.append(self.real_margin(stance))
    # swing: CoM glides on to W while the foot arcs to its target
    x, P = CL.sim_xP(sim)
    c0 = sim.rb.d.subtree_com[1][:2].copy()
    xs, xc = [], x
    n = 15
    step_dir = tgt[:2] - P[f][:2]  # front feet point along the step, the rear foot backward (+pi)
    yaw_step = np.arctan2(step_dir[1], step_dir[0]) + (np.pi if f == 2 else 0.0)
    if np.linalg.norm(step_dir) < 0.005:
      yaw_step = yaw0[f]
    dyaw = wrap(yaw_step - yaw0[f])
    for i in range(1, n + 1):
      s = i / n
      hz = np.clip((s - 0.2) / 0.6, 0, 1)
      hz = hz * hz * (3 - 2 * hz)
      z = (a.tail_lift if f == 2 and a.tail_lift > 0 else a.lift) * np.clip(min(s, 1 - s) / 0.2, 0, 1)
      p = P[f] + hz * (tgt - P[f]) + np.array([0, 0, z])
      kd = {f: step_dir / max(1e-9, np.linalg.norm(step_dir))} if f != 2 and np.linalg.norm(step_dir) > 0.005 else None
      xc, e = ik(pl, xc, P, f, p, c0 + s * (W - c0), self.z0, yaw_hold={j: yaw0[j] for j in stance},
                 yaw_swing={f: yaw0[f] + hz * dyaw}, knee_dir=kd)
      xs.append(xc)
      err = max(err, e)
    knee_in, knee_ang = -1e9, []
    sd = step_dir / max(1e-9, np.linalg.norm(step_dir))
    for xq in xs:
      pl.set(pl.qpos(xq))
      knee_in = max(knee_in, knee_inward(pl.m, pl.d, f))
      v = knee_vec(pl.m, pl.d, f)
      if np.linalg.norm(v) > 1e-4:
        knee_ang.append(np.degrees(np.arccos(np.clip(np.dot(v / np.linalg.norm(v), sd), -1, 1))))
    knee_ang = f"{np.mean(knee_ang[-5:]):.0f}" if knee_ang else "-" 
    # three segments (up, across, down) so the ILC also corrects the lifted pose
    segs = [(f"{label}: lift", xs[:3], f), (f"{label}: carry while the CoM glides on", xs[3:12], f), (f"{label}: put down", xs[12:], f)]
    z_before = sim.rb.d.qpos[2]
    errs, hh = self.play(segs, a.swing / 3 / a.speed, label)
    if a.debug:  # residual joint error at the end of the lift segment, trunk drop, pitch
      m = sim.rb.m
      names = [m.actuator(i).name for i in range(m.nu)]
      worst = np.argsort(-np.abs(errs[0]))[:4]
      print(f"  debug foot {f + 1}: lift-end residual " + ", ".join(f"{names[i]} {np.degrees(errs[0][i]):+.1f}" for i in worst)
            + f" deg; trunk z {1000 * (sim.rb.d.qpos[2] - z_before):+.1f} mm over the swing; planned (IK) lift "
            f"{1000 * self.lift_plan(xs, f, P):.0f} mm", flush=True)
    h = [max(hh)]
    if a.land_png and sim.frames:  # pose just after the foot is put down
      imageio.imwrite(a.out / f"{a.tag}_land_{k + 1:02d}_foot{f + 1}.png", sim.frames[-1])
    x2, P2 = CL.sim_xP(sim)
    land = 1000 * np.linalg.norm(P2[f][:2] - tgt[:2])
    slip = max(1000 * np.linalg.norm(P2[i][:2] - P_start[i][:2]) for i in stance)  # stance feet sliding
    yaw_err = np.degrees(wrap(foot_yaw(sim.rb.m, sim.rb.d, f) - yaw_step))
    d = sim.rb.d
    yaw = np.degrees(CL.yaw_of(x2))
    self.yaw_total += np.radians((yaw - np.degrees(self.yaw_prev) + 180) % 360 - 180)  # unwrapped
    self.yaw_prev = np.radians(yaw)
    print(f"step {k + 1:2d} foot {f + 1}: load before lift {' -> '.join(f'{100 * l:.0f}%' for l in loads)}, "
          f"real margin {' -> '.join(f'{m:.0f}' for m in self.dbg)} mm, lift {1000 * h[0]:.0f} mm, landing error {land:.0f} mm, stance slip {slip:.0f} mm, foot yaw vs step {yaw_err:+.0f} deg, knee inward {knee_in:+.0f} mm, knee vs step {knee_ang} deg, IK CoM error {1000 * err:.1f} mm, "
          f"CoM x {1000 * (d.subtree_com[1][0] - self.x0):+.0f} y {1000 * d.subtree_com[1][1]:+.0f} mm, "
          f"yaw {yaw:+.1f}, tilt {self.tilt():.1f}", flush=True)
    return dict(load=loads[-1], lift=h[0], land=land, yaw=yaw, slip=slip)

  def run(self):
    self.x0 = self.sim.rb.d.subtree_com[1][0]
    log = []
    t0 = self.sim.rb.d.time
    for k in range(10 ** 6):
      total = sum(n for _, n in self.legs) if self.legs else None
      if total is not None and k >= total:
        break
      if total is None and ((self.a.duration > 0 and self.sim.rb.d.time - t0 >= self.a.duration) or (self.a.duration <= 0 and k >= self.a.steps)):
        break
      try:
        log.append(self.step(k))
      except Exception as e:  # noqa: BLE001
        print(f"step {k + 1}: failed: {e}")
        break
      if self.tilt() > 45:
        print("fell")
        break
    d = self.sim.rb.d
    lifted = sum(1 for r in log if r["lift"] > 0.008)
    print(f"summary: {self.sim.rb.d.time - t0:.0f} s walked, {len(log)} steps, {lifted} lifted >= 8 mm, CoM travelled "
          f"{1000 * (d.subtree_com[1][0] - self.x0):.0f} mm along x, y {1000 * d.subtree_com[1][1]:+.0f} mm, "
          f"yaw {np.degrees(CL.yaw_of(CL.x_from_sim(d))):+.1f} deg, fell {self.tilt() > 45}, "
          f"stance slip mean {np.mean([r['slip'] for r in log]) if log else 0:.1f} mm, "
          f"speed {1000 * (d.subtree_com[1][0] - self.x0) / max(1e-6, self.sim.rb.d.time - t0):.1f} mm/s, "
          f"reference turned {np.degrees(self.psi_plan):.0f} deg, trunk turned {np.degrees(self.yaw_total):.0f} deg, "
          f"end {1000 * np.linalg.norm(d.subtree_com[1][:2] - self.start_xy):.0f} mm from the start")
    if self.a.export:
      import json
      m = self.pl.m
      self.a.export.write_text(json.dumps({
        "model": str(self.a.model), "x_layout": "base xyz (3), base rotation vector (3), joints",
        "source": f"tri_walk.py tag {self.a.tag}", "joint_names": [m.joint(j).name for j in range(1, m.njnt)],
        "segments": self.export}, indent=0))
      print(f"reference {self.a.export}: {len(self.export)} segments, "
            f"{sum(e['secs'] for e in self.export):.0f} s")
    mp4 = self.a.out / f"tri_walk_{self.a.tag}.mp4"
    imageio.mimwrite(mp4, self.sim.frames, fps=50, macro_block_size=1)
    print(f"video {mp4}")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", type=Path, required=True)
  ap.add_argument("--stride", type=float, default=0.06, help="per cycle: each foot steps this far")
  ap.add_argument("--steps", type=int, default=9)
  ap.add_argument("--margin", type=float, default=0.008)
  ap.add_argument("--lift", type=float, default=0.02)
  ap.add_argument("--tail-margin", type=float, default=0.0, help="margin before a tail lift (0: --margin)")
  ap.add_argument("--debug", action="store_true")
  ap.add_argument("--outline-scale", type=float, default=1.0,
                  help="shrink every foot outline about its centre (compliant ankles) when computing margins")
  ap.add_argument("--tail-lift", type=float, default=0.0, help="tail lift height (0: --lift)")
  ap.add_argument("--swing", type=float, default=1.5, help="seconds per swing")
  ap.add_argument("--overlap", action="store_true",
                  help="lift at once and shift the CoM during the swing (no shift-then-lift; not statically safe)")
  ap.add_argument("--lift-margin", type=float, default=None,
                  help="m, CoM margin inside the two stance feet required before a lift (default: --margin)")
  ap.add_argument("--pre-shift", type=float, default=-1.0,
                  help="share (0-1) of the CoM shift to W done before the lift; -1: shift to the safe entry point")
  ap.add_argument("--max-tilt", type=float, default=10.0, help="deg, trunk tilt allowed (main feet)")
  ap.add_argument("--tail-tilt", type=float, default=15.0, help="deg, trunk tilt allowed when the tail steps")
  ap.add_argument("--rubber", type=float, default=1.3, help="sole friction (rubber pad); 0 keeps the model's 0.9")
  ap.add_argument("--torsion", type=float, default=0.02, help="sole torsional friction (with --rubber)")
  ap.add_argument("--impratio", type=float, default=1.0, help=">1: elliptic friction cone with this impratio")
  ap.add_argument("--stance-weight", type=float, default=3000.0,
                  help="IK weight on planted soles; equal to the CoM weight (3000) lets an unreachable CoM drag them")
  ap.add_argument("--foot-yaw-w", type=float, default=0.0,
                  help="IK weight on foot yaw: swing foot turns to the step direction (rear: backward), planted feet hold theirs")
  ap.add_argument("--cam-elev", type=float, default=-40.0, help="camera elevation (deg); -89: top view")
  ap.add_argument("--cam-az", type=float, default=None, help="camera azimuth (deg); 0 with --cam-elev -89: +x up")
  ap.add_argument("--cam-fixed", default="", help="'dx,dy' (m): still camera aimed at the start + (dx, dy); draws the whole path")
  ap.add_argument("--cam-dist", type=float, default=0.8, help="camera distance (m) with --cam-fixed")
  ap.add_argument("--land-png", action="store_true", help="save a frame after every landing")
  ap.add_argument("--hold-stance-yaw", type=float, default=0.0, help="IK weight: planted feet keep their yaw")
  ap.add_argument("--knee-w", type=float, default=0.0,
                  help="IK weight pulling a front swing knee toward the step; >0 also forbids inward/backward knees")
  ap.add_argument("--turn", type=float, default=0.0, help="deg the reference turns per cycle (3 steps); stride 0 spins in place")
  ap.add_argument("--dir", type=float, default=0.0, help="travel direction (deg) relative to the body: 90 = left, 180 = back")
  ap.add_argument("--legs", default="", help="path plan 'dir:steps,...', e.g. '0:9,120:9,240:9' (a triangle); overrides --duration")
  ap.add_argument("--heading-fb", type=float, default=0.0,
                  help="deg: plan each step from the measured trunk heading, steering back to the plan by at most this much per step (0: open loop)")
  ap.add_argument("--speed", type=float, default=1.0, help="play every motion this many times faster")
  ap.add_argument("--duration", type=float, default=60.0, help="seconds of walking (sim time); 0: use --steps")
  ap.add_argument("--tries", type=int, default=2)
  ap.add_argument("--tag", default="m8")
  ap.add_argument("--export", type=Path, default=None, help="write the played poses as a walk reference (JSON)")
  ap.add_argument("--out", type=Path, default=Path("logs/tri_walk"))
  args = ap.parse_args()
  global STANCE_W, YAW_W, HOLD_W, KNEE_W
  STANCE_W = args.stance_weight
  YAW_W = args.foot_yaw_w
  HOLD_W = args.hold_stance_yaw
  KNEE_W = args.knee_w
  args.out.mkdir(parents=True, exist_ok=True)
  np.random.seed(0)
  CL.LEG_LABEL = {0: "1", 1: "2", 2: "3"}
  Walker(args).run()


if __name__ == "__main__":
  main()
