#!/usr/bin/env python3
"""Build the tripod-leg/tail robot (docs/ideas/01_tripod_leg_tail.md).

Starts from the legs-only Microduck (scripts/make_legs.py: pelvis + two 5-DoF
legs) and adds one auxiliary rear leg with 1 or 2 pitch joints:

    1 DoF: aux_pitch at the pelvis rear, one straight link, ball foot.
    2 DoF: aux_pitch + aux_knee, two links, ball foot.

Joint convention (both joints rotate about +y): angle 0 = link pointing straight
back (horizontal tail); positive = tip up (tail mode), negative = tip down
(support mode).

The aux-leg actuator is a PLACEHOLDER position servo (--aux-kp, --aux-tmax),
not a measured motor. Masses are placeholders too (see AUX_* constants).

Output:
    models/tripod_<n>dof/robot.xml, scene.xml, assets/
    keyframes: TAIL (aux leg raised), TRIPOD (aux foot on the ground, settled)

Usage:
    python scripts/make_tripod.py --dof 1
    python scripts/make_tripod.py --dof 2 --aux-length 0.22
    python -m mujoco.viewer --mjcf=models/tripod_2dof/scene.xml

License: derived from Microduck (Pollen Robotics), CC-BY-NC-SA-4.0.
"""

import argparse
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_legs  # noqa: E402

ROOT = make_legs.ROOT

# Aux leg geometry (trunk_base frame, metres) and placeholder masses (kg).
AUX_ROOT_POS = [-0.022, 0.0, 0.030]  # rear edge of the pelvis plate
AUX_RADIUS = 0.006                    # link capsule radius
AUX_FOOT_RADIUS = 0.010
AUX_ROOT_SERVO_MASS = 0.020           # servo at the root, lumped on the pelvis
AUX_KNEE_SERVO_MASS = 0.020           # servo at the knee (2 DoF only)
AUX_LINK_MASS_PER_M = 0.10            # 3D-printed tube, ~10 g per 10 cm
AUX_FOOT_MASS = 0.005

TAIL_ANGLE = 0.35        # rad, aux_pitch in tail mode (tip raised)
TRIPOD_KNEE = -0.9       # rad, aux_knee in support mode (2 DoF)
FOOT_PRESS = 0.003       # m the foot target goes below the floor in support mode


def capsule_inertial(body, length, mass):
    """Lump a link along -x as a thin rod."""
    body.explicitinertial = True
    body.mass = mass
    body.ipos = [-length / 2, 0, 0]
    i_long = mass * length**2 / 12
    body.inertia = [1e-7, i_long, i_long]
    body.fullinertia = [np.nan] * 6


def add_aux_joint(spec, body, name, rng, kp, tmax):
    body.add_joint(
        name=name,
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0, 1, 0],
        range=rng,
        damping=0.05,
        armature=0.002,
        frictionloss=0.005,
    )
    act = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    act.set_to_position(kp=kp)
    act.forcelimited = True
    act.forcerange = [-tmax, tmax]
    act.ctrlrange = rng
    act.ctrllimited = True


def link_geom(body, length, rgba):
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0, 0, 0, -length, 0, 0],
        size=[AUX_RADIUS, 0, 0],
        rgba=rgba,
        contype=0,
        conaffinity=0,
        mass=0,
    )


def build(dof, length, pelvis_mass, kp, tmax):
    spec = make_legs.build(pelvis_mass + AUX_ROOT_SERVO_MASS)
    trunk = spec.body("trunk_base")
    color = [0.25, 0.6, 0.9, 1]

    trunk.add_geom(  # root servo housing (visual)
        type=mujoco.mjtGeom.mjGEOM_BOX, pos=AUX_ROOT_POS, size=[0.012, 0.018, 0.010],
        rgba=[0.15, 0.15, 0.15, 1], contype=0, conaffinity=0, mass=0,
    )

    lengths = [length] if dof == 1 else [length / 2, length / 2]
    parent, pos = trunk, AUX_ROOT_POS
    names = ["aux_pitch", "aux_knee"][:dof]
    ranges = [[-1.4, 1.2], [-2.4, 0.6]]
    for i, (name, seg) in enumerate(zip(names, lengths)):
        body = parent.add_body(name=f"aux_link{i + 1}", pos=pos)
        add_aux_joint(spec, body, name, ranges[i], kp, tmax)
        link_geom(body, seg, color)
        mass = AUX_LINK_MASS_PER_M * seg
        if i == 1:  # knee servo sits at this link's root
            mass += AUX_KNEE_SERVO_MASS
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.012, 0.018, 0.010],
                          rgba=[0.15, 0.15, 0.15, 1], contype=0, conaffinity=0, mass=0)
        capsule_inertial(body, seg, mass)
        parent, pos = body, [-seg, 0, 0]

    foot = parent.add_body(name="aux_foot", pos=pos)
    foot.add_geom(
        name="aux_foot_collision", type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[AUX_FOOT_RADIUS, 0, 0], rgba=[0.9, 0.55, 0.2, 1],
        contype=1, conaffinity=1, condim=3, friction=[1.0, 0.005, 0.0001],
        mass=AUX_FOOT_MASS,
    )
    foot.add_site(name="aux_foot", size=[0.004, 0, 0])
    spec.add_sensor(name="aux_foot_force", type=mujoco.mjtSensor.mjSENS_TOUCH,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname="aux_foot")
    # The touch sensor needs a site volume that covers the contact point.
    spec.site("aux_foot").size = [AUX_FOOT_RADIUS * 1.5, 0, 0]

    spec.modelname = f"tripod_{dof}dof"
    return spec


SCENE = make_legs.SCENE.split("  <keyframe>")[0] + "  <keyframe>\n{keys}  </keyframe>\n</mujoco>\n"


def fmt(v):
    return " ".join(f"{x:.5f}" for x in v)


def settle_keyframes(model, dof):
    """TAIL: legs at STAND, aux raised. TRIPOD: lower the aux foot onto the floor."""
    d = mujoco.MjData(model)
    leg = np.array(make_legs.STAND_LEFT + make_legs.STAND_RIGHT)
    aux_tail = [TAIL_ANGLE] + [0.0] * (dof - 1)
    nq_leg = 7 + 10

    def reset(aux):
        mujoco.mj_resetData(model, d)
        d.qpos[2] = make_legs.TRUNK_Z
        d.qpos[3:7] = [1, 0, 0, 0]
        d.qpos[7:nq_leg] = leg
        d.qpos[nq_leg:] = aux
        d.ctrl[:] = np.r_[leg, aux]
        mujoco.mj_forward(model, d)

    def run(seconds):
        for _ in range(int(seconds / model.opt.timestep)):
            mujoco.mj_step(model, d)

    reset(aux_tail)
    run(1.0)
    tail = (d.qpos.copy(), d.ctrl.copy())

    # Support pose: with the body where TAIL settled, find the aux_pitch angle
    # that puts the foot bottom FOOT_PRESS below the floor.
    knee = [TRIPOD_KNEE] if dof == 2 else []
    site = model.site("aux_foot").id
    base = d.qpos.copy()

    def foot_bottom(pitch):
        d.qpos[:] = base
        d.qpos[nq_leg:] = [pitch] + knee
        mujoco.mj_kinematics(model, d)
        return d.site_xpos[site][2] - AUX_FOOT_RADIUS

    lo, hi = -1.4, TAIL_ANGLE
    if foot_bottom(lo) > -FOOT_PRESS:
        raise SystemExit("aux leg too short to reach the floor: increase --aux-length")
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if foot_bottom(mid) < -FOOT_PRESS else (lo, mid)
    support = [hi] + knee

    # Ramp from TAIL to the support target, then hold.
    d.qpos[:] = tail[0]
    d.qvel[:] = 0
    d.ctrl[:] = tail[1]
    mujoco.mj_forward(model, d)
    steps = int(1.0 / model.opt.timestep)
    for k in range(steps):
        a = (k + 1) / steps
        d.ctrl[10:] = (1 - a) * np.array(aux_tail) + a * np.array(support)
        mujoco.mj_step(model, d)
    run(1.0)
    tripod = (d.qpos.copy(), d.ctrl.copy())
    return tail, tripod, d


def report(model, d, dof):
    total = model.body_subtreemass[1]
    weight = total * -model.opt.gravity[2]
    touch = d.sensor("aux_foot_force").data[0]
    tau = d.actuator_force[10:]
    up = d.xmat[1][8]
    print(f"  total mass        {total * 1000:.0f} g (weight {weight:.2f} N)")
    print(f"  TRIPOD aux foot   {touch:.2f} N = {100 * touch / weight:.0f}% of weight")
    print(f"  TRIPOD aux torque " + ", ".join(
        f"{model.actuator(10 + i).name}={t:+.3f} Nm" for i, t in enumerate(tau)))
    print(f"  TRIPOD trunk      z={d.qpos[2] * 1000:.1f} mm, upright={up:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dof", type=int, choices=[1, 2], default=2)
    ap.add_argument("--aux-length", type=float, default=0.20, help="m, total aux leg length")
    ap.add_argument("--pelvis-mass", type=float, default=0.06, help="kg, without the aux servo")
    ap.add_argument("--aux-kp", type=float, default=2.0, help="Nm/rad, placeholder servo stiffness")
    ap.add_argument("--aux-tmax", type=float, default=1.5, help="Nm, placeholder servo torque limit")
    args = ap.parse_args()

    out = ROOT / f"models/tripod_{args.dof}dof"
    (out / "assets").mkdir(parents=True, exist_ok=True)

    spec = build(args.dof, args.aux_length, args.pelvis_mass, args.aux_kp, args.aux_tmax)
    for key in list(spec.keys):
        spec.delete(key)
    spec.compile()
    for mesh in spec.meshes:
        shutil.copy2(make_legs.SRC_DIR / "assets" / mesh.file, out / "assets" / mesh.file)
    header = (f"<!-- GENERATED by scripts/make_tripod.py --dof {args.dof} --aux-length "
              f"{args.aux_length} (from Microduck, Pollen Robotics, CC-BY-NC-SA-4.0). "
              "Do not edit: change the script. -->\n")
    (out / "robot.xml").write_text(header + spec.to_xml())

    (out / "scene.xml").write_text(SCENE.format(keys=""))
    model = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    tail, tripod, d = settle_keyframes(model, args.dof)
    keys = "".join(
        f'    <key name="{n}" qpos="{fmt(q)}" ctrl="{fmt(c)}"/>\n'
        for n, (q, c) in [("TAIL", tail), ("TRIPOD", tripod)])
    (out / "scene.xml").write_text(SCENE.format(keys=keys))
    mujoco.MjModel.from_xml_path(str(out / "scene.xml"))  # compiles with keys

    print(f"wrote {out}  ({model.nu} actuators: 10 legs + {args.dof} aux)")
    report(model, d, args.dof)


if __name__ == "__main__":
    main()
