#!/usr/bin/env python3
"""Build the tripod robot MJCF from spec.py.

Output (models/tripod/):
    robot.xml        the robot (Microduck naming: trunk_base, imu site/sensors,
                     <leg>_foot_collision geoms) so an mjlab task can load it
    scene.xml        floor + light + keyframes (one per spec.POSES entry)
    mass_ledger.json mass per part and category, for validate.py
    actuators.json   per-joint motor parameters for mjlab's DcMotorActuatorCfg

Geometry: servos are boxes with the real HD-1910 size and mass, placed with
their output shaft on the joint axis. Printed parts are boxes whose mass is
volume x density x fill. Visual geoms carry the mass; a few simple collision
geoms (feet, shanks, thighs, body) carry none.
"""

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spec as S  # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / "models/tripod"
LIMBS = tuple(S.MOUNTS)
LEG_JOINTS = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch")
LIMB_JOINTS = {l: LEG_JOINTS if S.MOUNTS[l]["ankle"] else LEG_JOINTS[:-1] for l in LIMBS}
JOINTS = [f"{l}_{j}" for l in LIMBS for j in LIMB_JOINTS[l]]

COLORS = {"servo": "0.12 0.12 0.14 1", "struct": "0.93 0.93 0.9 1",
          "rear": "0.3 0.6 0.9 1", "batt": "0.2 0.45 0.85 1",
          "elec": "0.1 0.5 0.2 1", "misc": "0.6 0.6 0.6 1"}


class Ledger:
    """Records every massive part so validate.py can audit the mass budget."""

    def __init__(self):
        self.items = []

    def add(self, category, name, mass, body):
        self.items.append(dict(category=category, name=name, mass=float(mass), body=body))
        return mass


LEDGER = Ledger()


def fmt(v):
    return " ".join(f"{x:.5g}" for x in v)


def printed_mass(size):
    return size[0] * size[1] * size[2] * S.MATERIAL.density * S.MATERIAL.fill


def geom_box(name, body, category, size, pos, mass=None, color=None, euler=None):
    """Visual box with mass. size is full L x W x H."""
    if mass is None:
        mass = printed_mass(size)
    LEDGER.add(category, name, mass, body)
    rot = f' euler="{fmt(euler)}"' if euler is not None else ""
    return (f'<geom name="{name}" class="visual" type="box" size="{fmt(np.array(size) / 2)}" '
            f'pos="{fmt(pos)}"{rot} mass="{mass:.6f}" rgba="{color or COLORS[category]}"/>')


def servo_box(name, body, size_xyz, pos):
    """Servo housing; size_xyz is the servo L/W/H mapped onto body axes."""
    mass = S.SERVO.mass + S.WIRING_MASS_PER_SERVO
    LEDGER.add("servo", name, S.SERVO.mass, body)
    LEDGER.add("wiring", name + "_cable", S.WIRING_MASS_PER_SERVO, body)
    return (f'<geom name="{name}" class="visual" type="box" size="{fmt(np.array(size_xyz) / 2)}" '
            f'pos="{fmt(pos)}" mass="{mass:.6f}" rgba="{COLORS["servo"]}"/>')


def fasteners(name, body, z=0.0):
    LEDGER.add("fasteners", name, S.FASTENERS_PER_JOINT, body)
    return (f'<geom name="{name}" class="visual" type="sphere" size="0.004" pos="0 0 {z}" '
            f'mass="{S.FASTENERS_PER_JOINT:.6f}" rgba="{COLORS["misc"]}"/>')


def leg_xml(limb):
    L = S.LEG
    sv = S.SERVO
    Ls, Ws, Hs = sv.size
    off = Ls / 2 - sv.shaft_from_end           # servo centre to shaft along L
    mount = S.MOUNTS[limb]
    col = COLORS["rear"] if limb == "rear" else COLORS["struct"]
    pw, pt = L.plate
    side = Hs / 2 + pt / 2 + 0.001             # plate offset from leg mid-plane
    r = L.ranges
    j = lambda n: f'range="{fmt(r[n])}"'  # noqa: E731

    def plates(prefix, body, length):
        out = []
        for k, y in (("a", side), ("b", -side)):
            out.append(geom_box(f"{prefix}_plate_{k}", body, "struct", (pw, pt, length),
                                (0, y, -length / 2), color=col))
        return "\n".join(out)

    thigh_b, shank_b = f"{limb}_thigh", f"{limb}_shank"
    foot_h = L.foot[2]
    return f"""
    <body name="{limb}_mount" pos="{fmt(mount['pos'])}" quat="{fmt(mount['quat'])}">
      {servo_box(f"{limb}_hip_yaw_servo", "trunk_base", (Ls, Ws, Hs), (-off, 0, Hs / 2))}
      <body name="{limb}_hip_yaw_link">
        <joint name="{limb}_hip_yaw" class="servo" axis="0 0 1" {j("hip_yaw")}/>
        {fasteners(f"{limb}_hip_yaw_fast", f"{limb}_hip_yaw_link", -0.006)}
        {geom_box(f"{limb}_yaw_bracket_top", f"{limb}_hip_yaw_link", "struct", (0.030, 0.024, 0.003), (-0.006, 0, -0.004), color=col)}
        {geom_box(f"{limb}_yaw_bracket_side", f"{limb}_hip_yaw_link", "struct", (0.003, 0.024, L.yaw_to_roll), (0.004, 0, -L.yaw_to_roll / 2), color=col)}
        {servo_box(f"{limb}_hip_roll_servo", f"{limb}_hip_yaw_link", (Hs, Ws, Ls), (-Hs / 2 - 0.002, 0, -L.yaw_to_roll + off))}
        <body name="{limb}_hip_roll_link" pos="0 0 {-L.yaw_to_roll}">
          <joint name="{limb}_hip_roll" class="servo" axis="1 0 0" {j("hip_roll")}/>
          {fasteners(f"{limb}_hip_roll_fast", f"{limb}_hip_roll_link")}
          {geom_box(f"{limb}_roll_bracket", f"{limb}_hip_roll_link", "struct", (0.003, 0.026, L.roll_to_pitch + 0.01), (0.004, 0, -L.roll_to_pitch / 2), color=col)}
          {servo_box(f"{limb}_hip_pitch_servo", f"{limb}_hip_roll_link", (Ws, Hs, Ls), (-0.012, 0, -L.roll_to_pitch + off))}
          <body name="{thigh_b}" pos="0 0 {-L.roll_to_pitch}">
            <joint name="{limb}_hip_pitch" class="servo" axis="0 1 0" {j("hip_pitch")}/>
            {fasteners(f"{limb}_hip_pitch_fast", thigh_b)}
            {plates(f"{limb}_thigh", thigh_b, L.thigh)}
            {servo_box(f"{limb}_knee_servo", thigh_b, (Ws, Hs, Ls), (0, 0, -L.thigh + off))}
            <geom name="{limb}_thigh_collision" class="collision" type="capsule"
                  fromto="0 0 -0.012 0 0 {-L.thigh + 0.012}" size="0.012"/>
            <body name="{shank_b}" pos="0 0 {-L.thigh}">
              <joint name="{limb}_knee" class="servo" axis="0 1 0" {j("knee")}/>
              {fasteners(f"{limb}_knee_fast", shank_b)}
              {plates(f"{limb}_shank", shank_b, L.shank)}
              <geom name="{limb}_shank_collision" class="collision" type="capsule"
                    fromto="0 0 -0.012 0 0 {-L.shank + 0.012}" size="0.012"/>
              {foot_xml(limb, shank_b, col, side, pt, off)}
            </body>
          </body>
        </body>
      </body>
    </body>"""


def foot_xml(limb, shank_b, col, side, pt, off):
    """Ankle servo + flat foot, or (no ankle) a fixed point tip on the shank."""
    L = S.LEG
    Ls, Ws, Hs = S.SERVO.size
    if not S.MOUNTS[limb]["ankle"]:
        r = S.TIP_RADIUS
        LEDGER.add("struct", f"{limb}_tip", S.TIP_MASS, shank_b)
        return f"""{geom_box(f"{limb}_tip_cap", shank_b, "struct", (0.022, 2 * side + pt, 0.006), (0, 0, -L.shank), color=col)}
              <geom name="{limb}_tip" class="visual" type="sphere" size="{r}" pos="0 0 {-L.shank - r}"
                    mass="{S.TIP_MASS}" rgba="0.15 0.15 0.15 1"/>
              <geom name="{limb}_foot_collision" class="foot" type="sphere" size="{r}" pos="0 0 {-L.shank - r}"/>
              <site name="{limb}_sole" pos="0 0 {-L.shank - 2 * r}" size="0.004"/>"""
    foot_h = L.foot[2]
    return f"""{servo_box(f"{limb}_ankle_servo", shank_b, (Ws, Hs, Ls), (0, 0, -L.shank + off))}
              <body name="{limb}_foot" pos="0 0 {-L.shank}">
                <joint name="{limb}_ankle_pitch" class="servo" axis="0 1 0" range="{fmt(L.ranges["ankle_pitch"])}"/>
                {fasteners(f"{limb}_ankle_fast", f"{limb}_foot")}
                {geom_box(f"{limb}_ankle_bracket", f"{limb}_foot", "struct", (0.026, 2 * side + pt, 0.003), (0, 0, -L.ankle_to_sole + foot_h + 0.0015), color=col)}
                {geom_box(f"{limb}_foot_plate", f"{limb}_foot", "struct", L.foot, (0.008, 0, -L.ankle_to_sole + foot_h / 2), color=col)}
                <geom name="{limb}_foot_collision" class="foot" type="box"
                      size="{fmt(np.array(L.foot) / 2)}" pos="0.008 0 {-L.ankle_to_sole + foot_h / 2}"/>
                <site name="{limb}_sole" pos="0.008 0 {-L.ankle_to_sole}" size="0.004"/>
              </body>"""


def trunk_xml():
    bx, by, bz = S.BODY.size
    w = S.BODY.wall
    area = 2 * (bx * by + bx * bz + by * bz)
    shell_mass = area * w * S.MATERIAL.density  # walls printed solid
    LEDGER.add("struct", "body_shell", shell_mass, "trunk_base")
    LEDGER.add("wiring", "body_harness", S.WIRING_MASS_BODY, "trunk_base")
    b = S.BATTERY
    LEDGER.add("battery", b.name, b.mass, "trunk_base")
    parts = [
        f'<geom name="body_shell" class="visual" type="box" size="{bx / 2} {by / 2} {bz / 2}" '
        f'mass="{shell_mass + S.WIRING_MASS_BODY:.6f}" rgba="{COLORS["struct"]}"/>',
        f'<geom name="{b.name}" class="visual" type="box" size="{fmt(np.array(b.size) / 2)}" '
        f'pos="{fmt(b.pos)}" mass="{b.mass}" rgba="{COLORS["batt"]}"/>',
        f'<geom name="body_collision" class="collision" type="box" size="{bx / 2} {by / 2} {bz / 2}"/>',
        f'<geom name="front_mark" class="visual" type="box" size="0.001 0.02 0.006" '
        f'pos="{bx / 2} 0 0" mass="0" rgba="1 0.55 0.1 1"/>',
    ]
    for c in S.ELECTRONICS:
        LEDGER.add("electronics", c.name, c.mass, "trunk_base")
        parts.append(f'<geom name="{c.name}" class="visual" type="box" size="{fmt(np.array(c.size) / 2)}" '
                     f'pos="{fmt(c.pos)}" mass="{c.mass}" rgba="{COLORS["elec"]}"/>')
    return "\n      ".join(parts)


def robot_xml():
    sv = S.SERVO
    legs = "".join(leg_xml(l) for l in LIMBS)
    acts = "\n    ".join(f'<position name="{n}" joint="{n}" class="servo"/>' for n in JOINTS)
    return f"""<mujoco model="tripod">
  <!-- GENERATED by robots/tripod/build.py from spec.py. Do not edit: change spec.py. -->
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.005" iterations="10" ls_iterations="20"/>
  <default>
    <default class="servo">
      <joint damping="{sv.damping}" armature="{sv.armature}" frictionloss="{sv.frictionloss}"/>
      <position kp="{sv.kp}" forcerange="{-sv.stall_torque} {sv.stall_torque}" inheritrange="1"/>
    </default>
    <default class="visual">
      <geom contype="0" conaffinity="0" group="2"/>
    </default>
    <!-- Robot collision geoms hit the floor (conaffinity 1) but not each other. -->
    <default class="collision">
      <geom contype="2" conaffinity="1" condim="1" group="3" mass="0" rgba="1 0.3 0.3 0.3"/>
    </default>
    <default class="foot">
      <geom contype="2" conaffinity="1" condim="3" priority="1" friction="{S.FOOT_FRICTION} 0.005 0.0001"
            group="3" mass="0" rgba="1 0.3 0.3 0.3"/>
    </default>
  </default>
  <worldbody>
    <body name="trunk_base" pos="0 0 0.2">
      <freejoint name="trunk_base_freejoint"/>
      {trunk_xml()}
      <site name="imu" pos="0 0 0.010" size="0.004"/>
      {legs}
    </body>
  </worldbody>
  <actuator>
    {acts}
  </actuator>
  <sensor>
    <framequat name="orientation" objtype="site" objname="imu"/>
    <gyro name="imu_ang_vel" site="imu"/>
    <velocimeter name="imu_lin_vel" site="imu"/>
    <accelerometer name="imu_accel" site="imu"/>
    <subtreeangmom name="root_angmom" body="trunk_base"/>
  </sensor>
</mujoco>
"""


SCENE = """<mujoco model="tripod_scene">
  <include file="robot.xml"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="135" elevation="-20" offwidth="1600" offheight="1200"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="grid" builtin="checker" mark="edge" rgb1="0.45 0.32 0.22" rgb2="0.4 0.28 0.19"
             markrgb="0.5 0.36 0.25" width="300" height="300"/>
    <material name="grid" texture="grid" texuniform="true" texrepeat="6 6" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid" friction="{floor} 0.005 0.0001"/>
  </worldbody>
  <keyframe>
{keys}  </keyframe>
</mujoco>
"""


def pose_q(m, pose):
    """Joint targets from a spec pose (ankle "flat" solved later in place())."""
    q = {}
    for limb in LIMBS:
        p = pose["limbs"][limb]
        q[f"{limb}_hip_yaw"] = p.get("yaw", 0.0)
        q[f"{limb}_hip_roll"] = p.get("roll", 0.0)
        q[f"{limb}_hip_pitch"] = p["pitch"]
        q[f"{limb}_knee"] = p["knee"]
        if S.MOUNTS[limb]["ankle"]:
            a = p.get("ankle", "flat")
            q[f"{limb}_ankle_pitch"] = 0.0 if a == "flat" else a
    return q


def _set(m, d, q, trunk_pitch):
    d.qpos[:] = 0
    d.qpos[3:7] = [math.cos(trunk_pitch / 2), 0, math.sin(trunk_pitch / 2), 0]
    for n, v in q.items():
        d.qpos[m.joint(n).qposadr[0]] = v
    _kin(m, d)


def _kin(m, d):
    """Forward kinematics plus subtree CoM (mj_kinematics alone leaves it stale)."""
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)


def flatten_feet(m, d, q, pose):
    """Solve ankles marked "flat" so each foot plate is level (in place)."""
    for _ in range(3):
        _set(m, d, q, pose["trunk_pitch"])
        for limb in LIMBS:
            if not S.MOUNTS[limb]["ankle"] or pose["limbs"][limb].get("ankle", "flat") != "flat":
                continue
            jid = m.joint(f"{limb}_ankle_pitch").id
            axis = d.xaxis[jid]
            zf = d.xmat[m.body(f"{limb}_foot").id].reshape(3, 3)[:, 2]
            ang = math.atan2(np.dot(np.cross(zf, [0, 0, 1]), axis), np.dot(zf, [0, 0, 1]))
            q[f"{limb}_ankle_pitch"] += ang


def place(m, d, q, pose, stance=None):
    """Set the pose, level the feet, and drop the lowest stance sole to z=0."""
    flatten_feet(m, d, q, pose)
    _set(m, d, q, pose["trunk_pitch"])
    stance = stance or [l for l in LIMBS if l not in pose.get("touch", ())]
    low = min(d.site_xpos[m.site(f"{l}_sole").id][2] for l in stance)
    d.qpos[2] -= low
    _kin(m, d)


def _with_pitch(pose, limbs, delta):
    p = {**pose, "limbs": {l: dict(v) for l, v in pose["limbs"].items()}}
    for l in limbs:
        p["limbs"][l]["pitch"] += delta
    return p


def _bisect(f, lo, hi, what):
    flo, fhi = f(lo), f(hi)
    if np.sign(flo) == np.sign(fhi):
        raise SystemExit(f"{what}: no solution in [{lo}, {hi}] ({flo:+.4f}, {fhi:+.4f})")
    for _ in range(40):
        mid = (lo + hi) / 2
        fm = f(mid)
        lo, hi, flo = (mid, hi, fm) if np.sign(fm) == np.sign(flo) else (lo, mid, flo)
    return hi


def balance(m, d, pose):
    """Shift the hip pitch of pose["balance"] limbs until the CoM is over their soles."""
    stance = pose["balance"]

    def err(delta):
        p = _with_pitch(pose, stance, delta)
        place(m, d, pose_q(m, p), p)
        soles = np.mean([d.site_xpos[m.site(f"{l}_sole").id][0] for l in stance])
        return d.subtree_com[1][0] - soles

    delta = _bisect(err, -1.3, 1.3, f"balance over {stance}")
    print(f"  balance: hip pitch offset {delta:+.3f} rad on {', '.join(stance)}")
    return _with_pitch(pose, stance, delta)


def touch(m, d, pose):
    """Solve the hip pitch of pose["touch"] limbs so their sole meets the floor."""
    for limb in pose.get("touch", ()):
        def height(delta, limb=limb):
            p = _with_pitch(pose, (limb,), delta)
            place(m, d, pose_q(m, p), p)
            return d.site_xpos[m.site(f"{limb}_sole").id][2] + 0.001  # 1 mm preload
        # Search from the joint's lower limit (limb raised toward its own front)
        # to hanging straight down (pitch 0), so the limb reaches the floor on
        # its own side instead of folding under the body.
        base = pose["limbs"][limb]["pitch"]
        delta = _bisect(height, S.LEG.ranges["hip_pitch"][0] - base, -base, f"touch {limb}")
        pose = _with_pitch(pose, (limb,), delta)
        print(f"  touch: {limb} hip pitch {pose['limbs'][limb]['pitch']:+.3f} rad")
    return pose


def solve_pose(m, d, pose):
    """Apply balance/touch, return (joint targets, qpos placed on the floor)."""
    if pose.get("balance"):
        pose = balance(m, d, pose)
    if pose.get("touch"):
        pose = touch(m, d, pose)
    q = pose_q(m, pose)
    place(m, d, q, pose)
    return q, d.qpos.copy()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "robot.xml").write_text(robot_xml())
    (OUT / "scene.xml").write_text(SCENE.format(floor=S.FLOOR_FRICTION, keys=""))
    m = mujoco.MjModel.from_xml_path(str(OUT / "scene.xml"))
    d = mujoco.MjData(m)
    keys = ""
    for name, pose in S.POSES.items():
        q, qpos = solve_pose(m, d, pose)
        keys += (f'    <key name="{name}" qpos="{fmt(qpos)}" '
                 f'ctrl="{fmt([q[n] for n in JOINTS])}"/>\n')
    (OUT / "scene.xml").write_text(SCENE.format(floor=S.FLOOR_FRICTION, keys=keys))
    m = mujoco.MjModel.from_xml_path(str(OUT / "scene.xml"))

    (OUT / "mass_ledger.json").write_text(json.dumps(LEDGER.items, indent=1))
    sv = S.SERVO
    (OUT / "actuators.json").write_text(json.dumps({
        "motor": sv.name, "joints": JOINTS,
        "stiffness_kp": sv.kp, "damping_kd": sv.damping,
        "saturation_effort": sv.stall_torque, "effort_limit": sv.stall_torque,
        "continuous_effort": sv.continuous_torque, "velocity_limit": sv.no_load_speed,
        "armature": sv.armature, "frictionloss": sv.frictionloss,
        "latency_s": sv.latency_s, "note": "see robots/tripod/spec.py for sources",
    }, indent=1))
    total = sum(i["mass"] for i in LEDGER.items)
    print(f"built {OUT}: {m.nbody} bodies, {m.nu} actuators, "
          f"mass {total * 1000:.0f} g (model {m.body_subtreemass[1] * 1000:.0f} g)")


if __name__ == "__main__":
    main()
