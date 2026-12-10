#!/usr/bin/env python3
"""Derive a legs-only robot from the Microduck model.

Keeps the two 5-DoF legs (hip yaw/roll/pitch, knee, ankle) and the two hip-yaw
servos mounted on the trunk. Removes the head/neck subtree (neck, head, mouth)
and every trunk part (shells, battery, PCB, power support), replacing them with
a simple pelvis plate that holds the two hip-yaw servos.

Output (self-contained, meshes copied):
    models/microduck_legs/robot.xml   the robot (10 actuated joints)
    models/microduck_legs/scene.xml   floor + light + keyframes (INIT, STAND)

Usage:
    python scripts/make_legs.py [--pelvis-mass 0.06]
    python -m mujoco.viewer --mjcf=models/microduck_legs/scene.xml

License: the Microduck model is CC-BY-NC-SA-4.0 (Pollen Robotics); this
derivative inherits that license.
"""

import argparse
import shutil
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "external/microduck_rl/src/mjlab_microduck/robot/microduck"
SRC = SRC_DIR / "robot_groundcontact.xml"
OUT_DIR = ROOT / "models/microduck_legs"

# Trunk meshes to keep: the hip-yaw servo housings and their bearings.
KEEP_TRUNK_MESHES = {"xl330_pg", "22x16x4_bearing__configuration__22x16x4_sealed"}
REMOVED_JOINTS = ["neck_pitch", "head_pitch", "head_yaw", "head_roll", "mouth"]

# Pelvis plate (trunk_base frame): sits on top of the two hip-yaw servos.
PLATE_POS = np.array([0.007, 0.0, 0.032])
PLATE_HALF = np.array([0.022, 0.034, 0.003])
TRUNK_Z = 0.12  # same standing height as Microduck: legs are unchanged

# Leg joint order: hip_yaw, hip_roll, hip_pitch, knee, ankle (left, then right).
STAND_LEFT = [0.0, -0.0873, -0.4579, -0.0049, 0.4530]
STAND_RIGHT = [0.0, 0.0873, 0.4579, 0.0049, -0.4530]


def box_inertia(mass, half):
    x, y, z = 2 * half
    return mass / 12.0 * np.array([y * y + z * z, x * x + z * z, x * x + y * y])


def build(pelvis_mass: float) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(SRC))
    trunk = spec.body("trunk_base")

    # 1. Drop the neck/head subtree and its actuators.
    spec.delete(spec.body("cable_guide"))
    for name in REMOVED_JOINTS:
        act = spec.actuator(name)
        if act is not None:
            spec.delete(act)

    # 2. Strip trunk geoms except the hip-yaw servos and bearings.
    for geom in list(trunk.geoms):
        if geom.meshname not in KEEP_TRUNK_MESHES:
            spec.delete(geom)

    # 3. Pelvis plate: visual + collision box.
    trunk.add_geom(
        name="pelvis_visual",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=PLATE_POS,
        size=PLATE_HALF,
        rgba=[0.9, 0.55, 0.2, 1],
        contype=0,
        conaffinity=0,
        group=2,
        mass=0,
    )
    trunk.add_geom(
        name="pelvis_collision",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=PLATE_POS,
        size=PLATE_HALF,
        group=3,
        mass=0,
    )

    # 4. Trunk inertia: plate + 2 servos + bearings, lumped as one box.
    trunk.explicitinertial = True
    trunk.mass = pelvis_mass
    trunk.ipos = [0.007, 0.0, 0.02]
    trunk.inertia = box_inertia(pelvis_mass, np.array([0.022, 0.035, 0.02]))
    trunk.iquat = [1, 0, 0, 0]
    trunk.fullinertia = [np.nan] * 6  # use the diagonal inertia above

    # 5. IMU at the pelvis centre (sensors reference the site by name).
    spec.site("imu").pos = PLATE_POS + [0, 0, PLATE_HALF[2]]

    # 6. Unused assets: drop meshes/materials no geom references anymore.
    used_meshes = {g.meshname for g in spec.geoms if g.meshname}
    for mesh in list(spec.meshes):
        if mesh.name not in used_meshes:
            spec.delete(mesh)
    used_mats = {g.material for g in spec.geoms if g.material}
    for mat in list(spec.materials):
        if mat.name not in used_mats:
            spec.delete(mat)

    spec.modelname = "microduck_legs"
    return spec


SCENE = """<mujoco model="microduck_legs_scene">
  <include file="robot.xml"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="160" elevation="-20"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4"
             rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <worldbody>
    <light pos="0 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
  </worldbody>
  <keyframe>
    <!-- 10 joints: left leg then right leg (hip_yaw, hip_roll, hip_pitch, knee, ankle). -->
    <key name="INIT" qpos="0 0 {z} 1 0 0 0  0 0 0 0 0  0 0 0 0 0" ctrl="0 0 0 0 0  0 0 0 0 0"/>
    <key name="STAND" qpos="0 0 {z} 1 0 0 0  {stand}" ctrl="{stand}"/>
  </keyframe>
</mujoco>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pelvis-mass", type=float, default=0.06,
                    help="kg: pelvis plate + 2 hip-yaw servos (default 0.06)")
    args = ap.parse_args()

    spec = build(args.pelvis_mass)
    for key in list(spec.keys):
        spec.delete(key)
    model = spec.compile()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "assets").mkdir(exist_ok=True)
    for mesh in spec.meshes:
        shutil.copy2(SRC_DIR / "assets" / mesh.file, OUT_DIR / "assets" / mesh.file)
    xml = spec.to_xml()
    header = ("<!-- GENERATED by scripts/make_legs.py from Microduck robot_groundcontact.xml"
              " (Pollen Robotics, CC-BY-NC-SA-4.0). Do not edit: change the script. -->\n")
    (OUT_DIR / "robot.xml").write_text(header + xml)

    stand = " ".join(f"{v:.4f}" for v in STAND_LEFT + STAND_RIGHT)
    (OUT_DIR / "scene.xml").write_text(SCENE.format(z=TRUNK_Z, stand=stand))

    scene = mujoco.MjModel.from_xml_path(str(OUT_DIR / "scene.xml"))
    names = [scene.joint(i).name for i in range(1, scene.njnt)]
    total = sum(scene.body_mass)
    print(f"wrote {OUT_DIR}")
    print(f"joints ({len(names)}): {', '.join(names)}")
    print(f"actuators: {scene.nu}, total mass: {total*1000:.0f} g "
          f"(Microduck: ~820 g), meshes: {model.nmesh}")


if __name__ == "__main__":
    main()
