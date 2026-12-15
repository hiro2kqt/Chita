"""Fall recovery [any fall -> 3 legs]: from any lying pose back to the three-leg SPIDER stance.

Every episode starts with the robot dropped from 10-20 cm in a random orientation (any roll, pitch
and yaw: on its side, on its back, nose down, ...), with random joint angles around SPIDER (up to
+-1.5 rad, clamped to the joint limits) and a random tumble (body and joint speeds), so it lands
the way a real fall would leave it. The policy then has to roll over, get its three feet under the
trunk and hold the SPIDER stance still until the end of the 6 s episode.

Built on the crawl task (SPIDER is its default pose, its sensors, servo model and observations),
with:
  - zero velocity commands, no gait clock terms, no tracking;
  - larger actions (1.0 rad per unit around SPIDER, the crawl uses 0.3): rolling over needs big
    joint motions;
  - no 'fell over' reset: lying down is the start, not a failure; only the time-out ends it;
  - rewards (rewards below): upright (dense, also pays half-way), then, once upright, trunk height,
    SPIDER pose and all three feet down; stillness once recovered; trunk on the ground costs.
"""

from __future__ import annotations

import math
import os

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp

from mjlab_tripod.robot import SPIDER_STATE, TRUNK
from mjlab_tripod.tasks import rewards as crawl_rewards
from mjlab_tripod.tasks.crawl_env_cfg import tripod_crawl_flat_env_cfg

_ROBOT = SceneEntityCfg("robot")
SPIDER_HEIGHT = SPIDER_STATE.pos[2]
EPISODE_S = 6.0
UPRIGHT_COS = math.cos(math.radians(20.0))  # 'upright' for the gated terms: tilt under 20 deg


def _cos_tilt(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """cos of the trunk tilt: 1 upright, 0 on its side, -1 on its back."""
  return -env.scene[asset_cfg.name].data.projected_gravity_b[:, 2]


def upright_dense(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """(1 + cos tilt) / 2 squared: 0 on its back, 0.25 on its side, 1 upright; pays every bit of
  progress while rolling over."""
  return torch.square((1.0 + _cos_tilt(env, asset_cfg)) / 2.0)


def _upright(env: ManagerBasedRlEnv) -> torch.Tensor:
  return (_cos_tilt(env) > UPRIGHT_COS).float()


def height_upright(env: ManagerBasedRlEnv, target: float, std: float,
                   asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """exp(-(trunk height - target)^2 / std^2), only while upright."""
  z = env.scene[asset_cfg.name].data.root_link_pos_w[:, 2]
  return torch.exp(-torch.square(z - target) / std**2) * _upright(env)


def pose_upright(env: ManagerBasedRlEnv, std: float, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """exp(-mean squared joint error to the default (SPIDER) pose / std^2), only while upright."""
  a = env.scene[asset_cfg.name]
  err = torch.square(a.data.joint_pos - a.data.default_joint_pos).mean(dim=1)
  return torch.exp(-err / std**2) * _upright(env)


def three_feet_down(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """1 while all three feet touch the ground and the trunk is upright."""
  f = env.scene[sensor_name].data.found > 0
  return (f[:, 0] & f[:, 1] & f[:, 2]).float() * _upright(env)


def recovered(env: ManagerBasedRlEnv, sensor_name: str, height_tol: float = 0.02,
              asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """1 when back in the stance: upright, three feet down, trunk within height_tol of SPIDER."""
  z = env.scene[asset_cfg.name].data.root_link_pos_w[:, 2]
  return three_feet_down(env, sensor_name) * ((z - SPIDER_HEIGHT).abs() < height_tol).float()


def still_when_recovered(env: ManagerBasedRlEnv, sensor_name: str,
                         asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Squared trunk linear + angular speed, counted only once recovered (hold it, do not fidget)."""
  a = env.scene[asset_cfg.name]
  v = torch.sum(torch.square(a.data.root_link_lin_vel_b), dim=1) + \
      0.1 * torch.sum(torch.square(a.data.root_link_ang_vel_b), dim=1)
  return v * recovered(env, sensor_name, asset_cfg=asset_cfg)


def tripod_recover_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = tripod_crawl_flat_env_cfg(play=play)
  cfg.episode_length_s = EPISODE_S
  feet = "feet_ground_contact"

  # -- start: any orientation, dropped, random joints, tumbling
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.2, 0.2), "y": (-0.2, 0.2), "z": (0.10, 0.20),
    "roll": (-math.pi, math.pi), "pitch": (-math.pi / 2, math.pi / 2), "yaw": (-math.pi, math.pi)}
  cfg.events["reset_base"].params["velocity_range"] = {
    "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.0),
    "roll": (-3.0, 3.0), "pitch": (-3.0, 3.0), "yaw": (-1.5, 1.5)}
  cfg.events["reset_robot_joints"] = EventTermCfg(
    func=envs_mdp.reset_joints_by_offset, mode="reset",
    params={"position_range": (-1.5, 1.5), "velocity_range": (-2.0, 2.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))})
  cfg.events.pop("push_robot", None)

  # -- actions: big motions allowed
  cfg.actions["joint_pos"].scale = 1.0

  # -- no motion commands
  tw = cfg.commands["twist"]
  tw.ranges.lin_vel_x = tw.ranges.lin_vel_y = tw.ranges.ang_vel_z = (0.0, 0.0)
  tw.rel_standing_envs = 1.0
  tw.heading_command = False
  tw.ranges.heading = None
  cfg.curriculum.pop("command_vel", None)

  # -- rewards: keep only smoothness / safety terms of the crawl, add the recovery terms
  keep = {"action_rate_l2", "joint_acc", "dof_pos_limits", "self_collisions", "body_ground", "body_ang_acc"}
  for k in list(cfg.rewards):
    if k not in keep:
      cfg.rewards.pop(k)
  cfg.rewards["action_rate_l2"].weight = -0.05
  cfg.rewards["body_ang_acc"].weight = -1.0e-5  # tumbling is part of the job
  cfg.rewards["body_ground"].weight = -0.2      # trunk on the ground: get off it
  cfg.rewards["upright_dense"] = RewardTermCfg(func=upright_dense, weight=3.0)
  cfg.rewards["height_upright"] = RewardTermCfg(
    func=height_upright, weight=2.0, params={"target": SPIDER_HEIGHT, "std": 0.03})
  cfg.rewards["pose_upright"] = RewardTermCfg(func=pose_upright, weight=2.0, params={"std": 0.4})
  cfg.rewards["three_feet_down"] = RewardTermCfg(
    func=three_feet_down, weight=2.0, params={"sensor_name": feet})
  cfg.rewards["recovered"] = RewardTermCfg(func=recovered, weight=3.0, params={"sensor_name": feet})
  cfg.rewards["still"] = RewardTermCfg(
    func=still_when_recovered, weight=-2.0, params={"sensor_name": feet})
  cfg.rewards["joint_speed_excess"] = RewardTermCfg(
    func=crawl_rewards.joint_speed_excess, weight=-0.05, params={"limit": 9.0})

  # -- terminations: only the time-out
  for k in list(cfg.terminations):
    if k != "time_out":
      cfg.terminations.pop(k)
  return cfg


# ---------------------------------------------------------------------------------------------
# r89: get up from lying STILL. The robot is first dropped and left to settle with its joints held
# (scripts/gen_lying_bank.py makes a bank of such settled poses); every episode starts from one of
# them at rest, so there is no fall momentum to use. Slow, smooth and calm: joint speed capped near
# 40 % of the servo, jitter once up and hops cost.

LYING_BANK = os.environ.get("LYING_BANK", "")
STATIC_EPISODE_S = 8.0


def hold_action(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The joint_pos action that holds the current joint angles (servos keep their last target)."""
  term = env.action_manager.get_term("joint_pos")
  a = env.scene["robot"]
  q = a.data.joint_pos[:, term._target_ids] + a.data.encoder_bias[:, term._target_ids]
  return (q - term.offset) / term.scale


_BANK: dict[str, torch.Tensor] = {}


def reset_lying(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, bank_path: str,
                asset_cfg: SceneEntityCfg = _ROBOT) -> None:
  """Reset to a random settled lying pose from the bank, everything at rest."""
  if not _BANK:
    b = torch.load(bank_path, map_location=env.device)
    _BANK.update({k: v.to(env.device) for k, v in b.items()})
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  a = env.scene[asset_cfg.name]
  i = torch.randint(0, _BANK["root_pos"].shape[0], (len(env_ids),), device=env.device)
  root = torch.zeros(len(env_ids), 13, device=env.device)
  root[:, :3] = _BANK["root_pos"][i] + env.scene.env_origins[env_ids]
  root[:, 3:7] = _BANK["root_quat"][i]
  a.write_root_state_to_sim(root, env_ids=env_ids)
  q = _BANK["joint_pos"][i]
  a.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)


def joint_vel_when_recovered(env: ManagerBasedRlEnv, sensor_name: str,
                             asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Sum of squared joint speeds once recovered: stand still, no shaking legs."""
  v = env.scene[asset_cfg.name].data.joint_vel
  return torch.sum(torch.square(v), dim=1) * recovered(env, sensor_name, asset_cfg=asset_cfg)


def hop(env: ManagerBasedRlEnv, sensor_name: str, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Upward trunk speed while no foot touches the ground: no jumping up."""
  f = env.scene[sensor_name].data.found > 0
  vz = env.scene[asset_cfg.name].data.root_link_lin_vel_w[:, 2].clamp(min=0.0)
  return vz * (~f.any(dim=1)).float()


ROBOT_GROUND = "robot_ground_touch"  # any part of the robot on the ground


def airborne(env: ManagerBasedRlEnv, sensor_name: str = ROBOT_GROUND) -> torch.Tensor:
  """1 while no part of the robot touches the ground (a jump / bounce: the whole body in the air)."""
  return (env.scene[sensor_name].data.found[:, 0] == 0).float()


def airborne_too_long(env: ManagerBasedRlEnv, steps: int, sensor_name: str = ROBOT_GROUND) -> torch.Tensor:
  """End the episode once the whole robot has been off the ground for `steps` steps in a row."""
  air = airborne(env, sensor_name) > 0
  buf = getattr(env, "_air_steps", None)
  if buf is None or buf.shape[0] != env.num_envs:
    buf = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
  buf = torch.where(air & (env.episode_length_buf > 1), buf + 1, torch.zeros_like(buf))
  env._air_steps = buf
  return buf >= steps


def tripod_recover_static_env_cfg(play: bool = False, drop_start: bool = False,
                                  bank_path: str = LYING_BANK, no_air: bool = False) -> ManagerBasedRlEnvCfg:
  """r89. drop_start keeps the r88 random drop (used to build the bank and for the eval video).
  no_air (r91): r89 bounced to flip over from its back (98 % of back starts). Any part of the robot
  must stay on the ground: each airborne step costs, 3 airborne steps in a row (60 ms) end the
  episode (losing the 'recovered' pay that follows), so it has to roll over with its legs."""
  cfg = tripod_recover_flat_env_cfg(play=play)
  cfg.scene.sensors = tuple(cfg.scene.sensors) + (ContactSensorCfg(
    name=ROBOT_GROUND,
    primary=ContactMatch(mode="subtree", pattern=TRUNK, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found",), reduce="netforce", num_slots=1),)
  cfg.episode_length_s = STATIC_EPISODE_S
  feet = "feet_ground_contact"
  if not drop_start:
    cfg.events.pop("reset_robot_joints", None)
    cfg.events["reset_base"] = EventTermCfg(func=reset_lying, mode="reset", params={"bank_path": bank_path})
  cfg.rewards["action_rate_l2"].weight = -0.5
  cfg.rewards["joint_speed_excess"].weight = -0.5
  cfg.rewards["joint_speed_excess"].params["limit"] = 5.0
  cfg.rewards["still_joints"] = RewardTermCfg(
    func=joint_vel_when_recovered, weight=-0.02, params={"sensor_name": feet})
  cfg.rewards["hop"] = RewardTermCfg(func=hop, weight=-20.0, params={"sensor_name": feet})
  if no_air:
    from mjlab.managers.termination_manager import TerminationTermCfg
    cfg.rewards["airborne"] = RewardTermCfg(func=airborne, weight=-10.0)
    cfg.terminations["airborne"] = TerminationTermCfg(func=airborne_too_long, params={"steps": 3})
  return cfg
