#!/usr/bin/env python3
"""Scripted static (quasi-static) 3-leg crawl over rough terrain.

No learning: a hand-written gait plus numerical inverse kinematics, executed in
full physics with the position servos (torque-limited) as the only actuators.

Gait, for each leg in turn (rear, left, right):
    1. shift   move the body (feet fixed) until the CoM is inside the support
               polygon of the other two contacts, with a margin
    2. lift    raise that foot
    3. swing   move it forward by STEP above the terrain
    4. place   lower it onto the terrain (height from a downward ray)
The plan is re-synced with the simulated state at every phase (closed loop at
the phase level only).

Terrain: flat start, a patch of random tiles 0..TILE_MAX high, then a step.

Outputs: models/tripod/scene_rough.xml, media/tripod_crawl.mp4,
robots/tripod/reports/crawl.md.

    MUJOCO_GL=egl .venv/bin/python robots/tripod/crawl.py [--cycles 8] [--seed 0]
"""

import argparse
import subprocess
import sys
from itertools import product
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build  # noqa: E402
import spec as S  # noqa: E402

ROOT = HERE.parents[1]
SCENE = ROOT / "models/tripod/scene.xml"
ROUGH = ROOT / "models/tripod/scene_rough.xml"
VIDEO = ROOT / "media/tripod_crawl.mp4"
REPORT = HERE / "reports/crawl.md"

# Gait parameters
STEP = 0.035          # m, forward step per leg per cycle
LIFT = 0.025          # m, foot clearance above the terrain during swing
MARGIN = 0.015        # m, required CoM distance inside the support polygon
PRESS = 0.002         # m, placed foot target below the terrain surface
T_SHIFT, T_LIFT, T_SWING, T_PLACE, T_SETTLE = 0.9, 0.35, 0.5, 0.35, 0.25
ORDER = ("rear", "left", "right")
FORWARD_BIAS = 0.012  # m, shift target is the safe point nearest to CoM + this (x)
# Crawl stance (body frame, m): sole positions and body height above the soles.
# Narrower than the SPIDER keyframe so the body can reach every support polygon.
# The rear tip sits just behind the body centre: then the line from one side
# foot to the tip passes near the CoM, so lifting the other side leg needs only a
# small body shift. BODY_H is the lowest the hip stack allows.
STANCE = {"left": (0.05, 0.065), "right": (0.05, -0.065), "rear": (-0.035, 0.0)}
BODY_H = 0.105

# Terrain
TILE = 0.04
TILE_MAX = 0.015
PATCH_X = (0.18, 0.62)
PATCH_Y = (-0.2, 0.2)
STEP_X, STEP_H = 0.70, 0.03

FPS = 30


# --------------------------------------------------------------------------- terrain
def make_scene(seed):
    rng = np.random.default_rng(seed)
    geoms = []
    for i, x in enumerate(np.arange(PATCH_X[0], PATCH_X[1], TILE)):
        for j, y in enumerate(np.arange(PATCH_Y[0], PATCH_Y[1], TILE)):
            h = rng.uniform(0.002, TILE_MAX)
            c = 0.45 + 0.4 * h / TILE_MAX
            geoms.append(f'<geom name="tile_{i}_{j}" type="box" pos="{x + TILE / 2} {y + TILE / 2} {h / 2}" '
                         f'size="{TILE / 2} {TILE / 2} {h / 2}" rgba="{c} {c * 0.8} {c * 0.6} 1"/>')
    geoms.append(f'<geom name="step" type="box" pos="{STEP_X + 0.3} 0 {STEP_H / 2}" '
                 f'size="0.3 0.3 {STEP_H / 2}" rgba="0.55 0.55 0.6 1"/>')
    text = SCENE.read_text().replace("</worldbody>", "    " + "\n    ".join(geoms) + "\n  </worldbody>", 1)
    ROUGH.write_text(text)
    return mujoco.MjModel.from_xml_path(str(ROUGH))


def terrain_z(m, d, x, y):
    """Terrain height under (x, y): downward ray against group-0 (static) geoms."""
    geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    gid = np.zeros(1, dtype=np.int32)
    dist = mujoco.mj_ray(m, d, np.array([x, y, 0.5]), np.array([0, 0, -1.0]), geomgroup, 1, -1, gid)
    return 0.5 - dist if dist >= 0 else 0.0


# --------------------------------------------------------------------------- kinematics
class Kin:
    """Planning copy of the model: set body pose + joints, solve leg IK."""

    def __init__(self, m):
        self.m = m
        self.d = mujoco.MjData(m)
        self.adr = {l: [m.jnt_qposadr[m.joint(f"{l}_{j}").id] for j in build.LIMB_JOINTS[l]]
                    for l in build.LIMBS}
        self.dof = {l: [m.jnt_dofadr[m.joint(f"{l}_{j}").id] for j in build.LIMB_JOINTS[l]]
                    for l in build.LIMBS}
        self.rng = {l: m.jnt_range[[m.joint(f"{l}_{j}").id for j in build.LIMB_JOINTS[l]]]
                    for l in build.LIMBS}

    def set(self, qpos):
        self.d.qpos[:] = qpos
        build._kin(self.m, self.d)

    def sole(self, limb):
        return self.d.site_xpos[self.m.site(f"{limb}_sole").id].copy()

    def ik_leg(self, limb, target, iters=60):
        """Move only this leg's joints so its sole reaches target (foot flat if it has an ankle)."""
        m, d = self.m, self.d
        flat = S.MOUNTS[limb]["ankle"]
        site = m.site(f"{limb}_sole").id
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            build._kin(m, d)
            err = target - d.site_xpos[site]
            mujoco.mj_jacSite(m, d, jacp, jacr, site)
            J, e = jacp[:, self.dof[limb]], err
            if flat:
                zf = d.xmat[m.body(f"{limb}_foot").id].reshape(3, 3)[:, 2]
                w = np.cross(zf, [0, 0, 1])
                J = np.vstack([J, 0.05 * jacr[:2, self.dof[limb]]])
                e = np.concatenate([err, 0.05 * w[:2]])
            if np.linalg.norm(e) < 2e-4:
                break
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(len(e)), e)
            q = np.clip(d.qpos[self.adr[limb]] + dq, self.rng[limb][:, 0], self.rng[limb][:, 1])
            d.qpos[self.adr[limb]] = q
        build._kin(m, d)
        return float(np.linalg.norm(target - d.site_xpos[site]))

    def solve(self, body_xyz, body_quat, feet):
        """Body pose + world sole targets for all legs -> joint vector, worst IK error."""
        self.d.qpos[:3] = body_xyz
        self.d.qpos[3:7] = body_quat
        worst = max(self.ik_leg(l, feet[l]) for l in build.LIMBS)
        return self.d.qpos.copy(), worst


# --------------------------------------------------------------------------- support polygon
def foot_points(m, d, limb):
    """Ground contact points of a planted limb (foot plate corners, or the tip)."""
    if not S.MOUNTS[limb]["ankle"]:
        return [d.site_xpos[m.site(f"{limb}_sole").id][:2].copy()]
    g = m.geom(f"{limb}_foot_collision").id
    R, c, h = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_size[g]
    return [(c + R @ np.array([sx * h[0], sy * h[1], -h[2]]))[:2] for sx, sy in product((-1, 1), (-1, 1))]


def hull(P):
    P = sorted(map(tuple, P))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def margin(H, p):
    """Signed distance of p inside convex polygon H (counter-clockwise); > 0 inside."""
    out = []
    for i in range(len(H)):
        a, b = H[i], H[(i + 1) % len(H)]
        e = b - a
        n = np.array([-e[1], e[0]]) / np.linalg.norm(e)
        out.append((p - a) @ n)
    return min(out)


def nearest_safe_point(H, p, want):
    """Point closest to p that lies at least `want` inside polygon H (coarse grid).
    Falls back to the deepest point if no point is that deep. Returns (point, depth)."""
    lo, hi = H.min(0), H.max(0)
    best, deepest = None, (-1e9, H.mean(0))
    for x in np.linspace(lo[0], hi[0], 40):
        for y in np.linspace(lo[1], hi[1], 40):
            c = np.array([x, y])
            mg = margin(H, c)
            if mg > deepest[0]:
                deepest = (mg, c)
            if mg >= want and (best is None or np.linalg.norm(c - p) < np.linalg.norm(best - p)):
                best = c
    return (best, want) if best is not None else (deepest[1], deepest[0])


# --------------------------------------------------------------------------- runner
class Crawler:
    def __init__(self, m, record):
        self.m, self.d = m, mujoco.MjData(m)
        self.kin = Kin(m)
        mujoco.mj_resetDataKeyframe(m, self.d, m.key("SPIDER").id)
        mujoco.mj_forward(m, self.d)
        self.ctrl_adr = [m.jnt_qposadr[m.actuator_trnid[a][0]] for a in range(m.nu)]
        # Crawl stance by IK from the SPIDER keyframe, placed on the floor.
        self.body_h = BODY_H
        feet = {l: np.array([*STANCE[l], 0.0]) for l in build.LIMBS}
        self.kin.set(self.d.qpos)
        q, err = self.kin.solve(np.array([0, 0, BODY_H]), np.array([1.0, 0, 0, 0]), feet)
        if err > 0.002:
            raise SystemExit(f"crawl stance unreachable (IK error {err * 1000:.0f} mm)")
        self.d.qpos[:] = q
        self.d.ctrl[:] = [q[a] for a in self.ctrl_adr]
        mujoco.mj_forward(m, self.d)
        self.feet = {l: self.d.site_xpos[m.site(f"{l}_sole").id].copy() for l in build.LIMBS}
        self.log = []
        self.aborted = False
        self.peak_tau = np.zeros(m.nu)
        self.min_up = 1.0
        self.frames = record
        self.t_next = 0.0
        if record is not None:
            self.r = mujoco.Renderer(m, 480, 640)
            self.cam = mujoco.MjvCamera()

    # -- execution
    def move(self, q_target, T):
        """Ramp servo targets to q_target over T seconds (smoothstep), stepping physics."""
        m, d = self.m, self.d
        c0 = d.ctrl.copy()
        c1 = np.array([q_target[a] for a in self.ctrl_adr])
        n = max(1, int(T / m.opt.timestep))
        for i in range(n):
            a = (i + 1) / n
            a = a * a * (3 - 2 * a)
            d.ctrl[:] = (1 - a) * c0 + a * c1
            mujoco.mj_step(m, d)
            self.peak_tau = np.maximum(self.peak_tau, np.abs(d.actuator_force))
            self.min_up = min(self.min_up, d.xmat[1][8])
            self.render()

    def render(self):
        if self.frames is None or self.d.time < self.t_next:
            return
        self.t_next += 1 / FPS
        com = self.d.subtree_com[1]
        self.cam.lookat[:] = [com[0], com[1], 0.05]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.6, 125, -22
        self.r.update_scene(self.d, self.cam)
        self.frames.stdin.write(self.r.render().tobytes())

    # -- planning helpers
    def body_now(self):
        q = self.d.qpos
        yaw = np.arctan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2))
        return q[:3].copy(), np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])

    def plan(self, body_xyz, quat, feet):
        self.kin.set(self.d.qpos)
        return self.kin.solve(body_xyz, quat, feet)

    def shift_for(self, lifted):
        """Body target putting the CoM inside the other legs' support with MARGIN.

        Moves the body toward the nearest safe point; if a planted foot would go
        out of reach (IK error), the move is shortened until every leg reaches.
        """
        m, d = self.m, self.d
        H = hull([p for l in build.LIMBS if l != lifted for p in foot_points(m, d, l)])
        com0 = d.subtree_com[1][:2].copy()
        target, depth = nearest_safe_point(H, com0 + [FORWARD_BIAS, 0], MARGIN)
        xyz, quat = self.body_now()
        xyz[2] = np.mean([self.feet[l][2] for l in build.LIMBS]) + self.body_h
        base = xyz.copy()
        delta = np.zeros(2)
        for _ in range(5):  # body offset that puts the CoM on target
            trial = base.copy()
            trial[:2] += delta
            q, err = self.plan(trial, quat, self.feet)
            self.kin.set(q)
            delta += target - self.kin.d.subtree_com[1][:2]
        frac = 1.0
        while True:  # shorten until reachable
            trial = base.copy()
            trial[:2] += frac * delta
            q, err = self.plan(trial, quat, self.feet)
            if err < 0.002 or frac < 0.05:
                break
            frac *= 0.8
        self.kin.set(q)
        mg = margin(H, self.kin.d.subtree_com[1][:2])
        return q, err, mg, depth, frac

    def step_leg(self, limb):
        m, d = self.m, self.d
        q, err, mg, depth, frac = self.shift_for(limb)
        entry = dict(t=d.time, leg=limb, ik_err=err, planned_margin=mg)
        if frac < 1:
            entry["note"] = f"shift cut to {frac:.0%} (reach)"
        elif mg < MARGIN:
            entry["note"] = f"support too small (deepest point {depth * 1000:.0f} mm)"
        self.move(q, T_SHIFT)
        self.move(q, T_SETTLE)
        # Feedback: servos sag under load, so measure the real CoM and correct.
        H = hull([p for l in build.LIMBS if l != limb for p in foot_points(m, d, l)])
        for _ in range(3):
            actual = margin(H, d.subtree_com[1][:2])
            if actual >= MARGIN:
                break
            goal, _ = nearest_safe_point(H, d.subtree_com[1][:2], MARGIN)
            xyz, quat = self.body_now()
            xyz[2] = np.mean([self.feet[l][2] for l in build.LIMBS]) + self.body_h
            xyz[:2] = q[:2] + (goal - d.subtree_com[1][:2])  # planned body + CoM error
            q, err = self.plan(xyz, quat, self.feet)
            self.move(q, 0.4)
            self.move(q, T_SETTLE)
        entry["actual_margin"] = margin(H, d.subtree_com[1][:2])
        if entry["actual_margin"] < 0.003:  # never lift with the CoM outside the support
            entry["note"] = (entry.get("note", "") + " ABORT: CoM outside support, leg not lifted").strip()
            entry.update(placed_err=0.0, tilt_deg=float(np.degrees(np.arccos(min(1, d.xmat[1][8])))),
                         x=float(d.subtree_com[1][0]))
            self.log.append(entry)
            self.aborted = True
            return
        # re-sync planted feet with reality
        for l in build.LIMBS:
            self.feet[l] = d.site_xpos[m.site(f"{l}_sole").id].copy()
        xyz, quat = self.body_now()
        start = self.feet[limb].copy()
        # Next foothold: nominal stance around the current body, STEP ahead.
        yaw = 2 * np.arctan2(quat[3], quat[0])
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        goal_xy = xyz[:2] + R @ (np.array(STANCE[limb]) + [STEP, 0])
        ground = terrain_z(m, d, *goal_xy)
        if S.MOUNTS[limb]["ankle"]:  # flat foot rests on the highest point under its plate
            hx, hy = S.LEG.foot[0] / 2, S.LEG.foot[1] / 2
            ground = max(terrain_z(m, d, goal_xy[0] + sx, goal_xy[1] + sy)
                         for sx in (-hx, 0, hx) for sy in (-hy, 0, hy))
        top = max(start[2], ground) + LIFT
        waypoints = [(np.array([*start[:2], top]), T_LIFT),
                     (np.array([*goal_xy, top]), T_SWING),
                     (np.array([*goal_xy, ground - PRESS]), T_PLACE)]
        for k, (target, T) in enumerate(waypoints):
            feet = dict(self.feet)
            feet[limb] = target
            q, e = self.plan(xyz, quat, feet)
            entry["ik_err"] = max(entry["ik_err"], e)
            self.move(q, T)
            if k == 1:  # top of swing: is the foot really off the ground?
                sole = d.site_xpos[m.site(f"{limb}_sole").id]
                entry["clear"] = sole[2] - terrain_z(m, d, sole[0], sole[1])
        self.move(q, T_SETTLE)
        self.feet[limb] = d.site_xpos[m.site(f"{limb}_sole").id].copy()
        entry["placed_err"] = float(np.linalg.norm(self.feet[limb][:2] - goal_xy))
        entry["tilt_deg"] = float(np.degrees(np.arccos(min(1, d.xmat[1][8]))))
        entry["x"] = float(d.subtree_com[1][0])
        self.log.append(entry)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cycles", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    m = make_scene(args.seed)
    ff = None
    if not args.no_video:
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", "640x480", "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p",
                               "-vcodec", "libx264", str(VIDEO)], stdin=subprocess.PIPE)
    c = Crawler(m, ff)
    x0 = c.d.subtree_com[1][0]
    c.move(c.d.qpos.copy(), 0.5)  # settle
    fell = False
    for cycle in range(args.cycles):
        for limb in ORDER:
            c.step_leg(limb)
            if c.min_up < 0.7:
                fell = True
                break
            if c.aborted:
                break
        if fell or c.aborted:
            break
    if ff:
        ff.stdin.close()
        ff.wait()

    sv = S.SERVO
    dist = c.d.subtree_com[1][0] - x0
    j = int(np.argmax(c.peak_tau))
    L = ["# Static crawl test", "",
         f"seed {args.seed}; terrain tiles up to {TILE_MAX * 1000:.0f} mm, then a {STEP_H * 1000:.0f} mm step "
         f"at x = {STEP_X:.2f} m; step {STEP * 1000:.0f} mm, lift {LIFT * 1000:.0f} mm, "
         f"CoM margin target {MARGIN * 1000:.0f} mm", "",
         f"- result: **{'FELL' if fell else 'STOPPED (could not shift CoM)' if c.aborted else 'completed'}** "
         f"after {len(c.log)} leg steps, "
         f"{c.d.time:.1f} s sim time",
         f"- distance (CoM): {dist * 100:.1f} cm, speed {dist / c.d.time * 100:.1f} cm/s",
         f"- worst body tilt: {np.degrees(np.arccos(min(1, c.min_up))):.1f} deg",
         f"- peak servo torque: {m.actuator(j).name} {c.peak_tau[j]:.2f} Nm "
         f"({100 * c.peak_tau[j] / sv.stall_torque:.0f}% stall)", "",
         "| t s | leg | CoM margin planned / actual mm | foot clearance mm | IK err mm | foot placed err mm | tilt deg | note |",
         "|---|---|---|---|---|---|---|---|"]
    for e in c.log:
        L.append(f"| {e['t']:.1f} | {e['leg']} | {e['planned_margin'] * 1000:+.0f} / "
                 f"{e['actual_margin'] * 1000:+.0f} | {e.get('clear', 0) * 1000:.0f} | {e['ik_err'] * 1000:.1f} | "
                 f"{e['placed_err'] * 1000:.0f} | {e['tilt_deg']:.1f} | {e.get('note', '')} |")
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(L) + "\n")
    print("\n".join(L[:9]))
    if ff:
        print(f"video: {VIDEO}")


if __name__ == "__main__":
    main()
