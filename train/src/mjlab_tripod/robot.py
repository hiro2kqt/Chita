"""Tripod robot entity for mjlab.

The MJCF comes from a frozen release (robots/tripod/releases/<version>/) so
training is reproducible on any machine without running build.py. Override
with the TRIPOD_MODEL environment variable (path to a robot.xml whose folder
also holds scene.xml and actuators.json), e.g. models/tripod/robot.xml for the
latest local build.
"""

import json
import os
from pathlib import Path

import mujoco

from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

REPO = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = REPO / "robots/tripod/releases/0.1.0/robot.xml"
ROBOT_XML = Path(os.environ.get("TRIPOD_MODEL", DEFAULT_MODEL)).resolve()
MODEL_DIR = ROBOT_XML.parent
assert ROBOT_XML.exists(), f"robot model not found: {ROBOT_XML}"

MOTOR = json.loads((MODEL_DIR / "actuators.json").read_text())

# Joints driven by a servo: those with an <actuator> in the model XML. Experiment
# models may add passive hinges (t_foot: the T bar's roll), which must not get one.
import re as _re
_XML = ROBOT_XML.read_text()
ACTUATED_JOINTS = tuple(_re.findall(r'<position[^>]*joint="([^"]+)"', _XML))
_ALL_JOINTS = tuple(_re.findall(r'<joint name="([^"]+)"', _XML))
PASSIVE_JOINTS = tuple(j for j in _ALL_JOINTS if j not in ACTUATED_JOINTS)

LIMBS = ("left", "right", "rear")
FOOT_GEOMS = tuple(f"{l}_foot_collision" for l in LIMBS)
SOLE_SITES = tuple(f"{l}_sole" for l in LIMBS)
TRUNK = "trunk_base"


def get_spec() -> mujoco.MjSpec:
  """Robot MJCF without its XML actuators (mjlab adds the DC-motor actuators)."""
  spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
  for act in list(spec.actuators):
    spec.delete(act)
  return spec


def _keyframe(name: str) -> tuple[tuple[float, float, float], dict[str, float]]:
  """Root position and joint angles of a scene.xml keyframe."""
  m = mujoco.MjModel.from_xml_path(str(MODEL_DIR / "scene.xml"))
  k = m.key(name)
  joints = {m.joint(j).name: float(k.qpos[m.jnt_qposadr[j]]) for j in range(1, m.njnt)}
  return tuple(float(v) for v in k.qpos[:3]), joints


##
# Actuators: Feetech HD-1910 as a DC motor (torque falls linearly with speed).
##

# PD derivative gain of the servo firmware loop [est, TODO measure].
SERVO_KD = 0.1

ACTUATOR = DcMotorActuatorCfg(
  # every joint with a servo in the XML (passive hinges excluded)
  target_names_expr=tuple(f"^{j}$" for j in ACTUATED_JOINTS),
  stiffness=MOTOR["stiffness_kp"],
  damping=SERVO_KD,
  effort_limit=MOTOR["saturation_effort"],
  saturation_effort=MOTOR["saturation_effort"],
  velocity_limit=MOTOR["velocity_limit"],
  armature=MOTOR["armature"],
  frictionloss=MOTOR["frictionloss"],
  viscous_damping=MOTOR["damping_kd"],
  # Bus + firmware latency 10-30 ms = 2-6 physics steps of 5 ms.
  delay_min_lag=2,
  delay_max_lag=6,
)

##
# Collisions: every *_collision geom collides with the terrain AND with the
# robot's other parts (MuJoCo skips parent/child pairs). Feet get friction.
##

_FEET = r"^(left|right|rear)_foot_collision$"
COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={_FEET: 3, ".*_collision": 1},
  priority={_FEET: 1},
  friction={_FEET: (0.9,)},
)

##
# Initial state: the SPIDER keyframe (3-leg stance).
##

_POS, _JOINTS = _keyframe("SPIDER")
SPIDER_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, _POS[2] + 0.005),
  joint_pos=_JOINTS,
  joint_vel={".*": 0.0},
)

ARTICULATION = EntityArticulationInfoCfg(
  actuators=(ACTUATOR,),
  soft_joint_pos_limit_factor=0.95,
)


def get_tripod_robot_cfg() -> EntityCfg:
  """Fresh robot config (a new instance each call: configs get mutated)."""
  return EntityCfg(
    init_state=SPIDER_STATE,
    collisions=(COLLISION,),
    spec_fn=get_spec,
    articulation=ARTICULATION,
  )
