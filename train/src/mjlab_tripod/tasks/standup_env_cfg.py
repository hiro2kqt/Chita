"""Stand up: from the three-leg SPIDER stance to the two-leg stance (tail up), then hold still.

Built on the biped task (its pose, action offset and rewards are the two-leg stance) with:
  - every episode reset into the SPIDER keyframe (joints and root height), so the policy has to
    lift the trunk to TRUNK_HEIGHT and take the tail off the ground;
  - zero velocity commands and no gait clock terms (no stepping needed);
  - a wider, heavier trunk-height reward (the start is far below the target) and no 'too low'
    reset (the start is below MIN_HEIGHT);
  - 5 s episodes: about 2 s to stand, the rest to hold.
"""

from __future__ import annotations

import math

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_tripod.robot import SPIDER_STATE
from mjlab_tripod.tasks.actions import ramped
from mjlab_tripod.tasks.biped_env_cfg import ACTION_ALPHA, TRUNK_HEIGHT, tripod_biped_flat_env_cfg


def reset_joints_to(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, joint_pos: dict[str, float],
                    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> None:
  """Set the joints to a fixed pose (names as in the model), zero speed."""
  asset = env.scene[asset_cfg.name]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  q = asset.data.default_joint_pos[env_ids].clone()
  for i, n in enumerate(asset.joint_names):
    if n in joint_pos:
      q[:, i] = joint_pos[n]
  asset.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)


RAMP_S = 2.0


def tail_down_late(env: ManagerBasedRlEnv, sensor_name: str, after_s: float) -> torch.Tensor:
  """1 while the tail touches the ground after after_s into the episode."""
  late = env.episode_length_buf.float() * env.step_dt > after_s
  return ((env.scene[sensor_name].data.found[:, 2] > 0) & late).float()


def two_leg_stance(env: ManagerBasedRlEnv, sensor_name: str, after_s: float) -> torch.Tensor:
  """1 while both main feet are down and the tail is up, after after_s."""
  late = env.episode_length_buf.float() * env.step_dt > after_s
  f = env.scene[sensor_name].data.found > 0
  return (f[:, 0] & f[:, 1] & ~f[:, 2] & late).float()


TAIL_POSE = {"rear_hip_yaw": 0.0, "rear_hip_roll": 0.0, "rear_hip_pitch": -2.0, "rear_knee": 0.65,
             "rear_foot_roll": 0.0}  # the two-leg keyframe (biped_env_cfg.BIPED_JOINTS)


def tail_pose_late(env: ManagerBasedRlEnv, after_s: float, std: float, target_pose: dict | None = None,
                   asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """exp(-mean squared tail joint error / std^2) to target_pose (default: the two-leg keyframe),
  after after_s."""
  asset = env.scene[asset_cfg.name]
  pose = target_pose or TAIL_POSE
  ids = [i for i, n in enumerate(asset.joint_names) if n in pose]
  target = torch.tensor([pose[asset.joint_names[i]] for i in ids], device=env.device)
  err = torch.square(asset.data.joint_pos[:, ids] - target).mean(dim=1)
  late = env.episode_length_buf.float() * env.step_dt > after_s
  return torch.exp(-err / std**2) * late.float()


def tail_vel_late(env: ManagerBasedRlEnv, after_s: float,
                  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """Sum of squared tail joint speeds after after_s (rear_foot_roll counted x4): a still tail."""
  asset = env.scene[asset_cfg.name]
  ids = [i for i, n in enumerate(asset.joint_names) if n in TAIL_POSE]
  w = torch.tensor([4.0 if asset.joint_names[i] == "rear_foot_roll" else 1.0 for i in ids], device=env.device)
  v = torch.square(asset.data.joint_vel[:, ids]) * w
  late = env.episode_length_buf.float() * env.step_dt > after_s
  return v.sum(dim=1) * late.float()


# r93: the tail the user posed in the drag tool (servo 1..5 = 0, 0, -19, -34, 0 deg): hanging
# down and back with a slight bend; the knee bends the other way, so it needs the two-way tail
# knee model (experiments/t_foot_ankle_light_noyaw_tailknee).
TAIL_POSE_R93 = {"rear_hip_yaw": 0.0, "rear_hip_roll": 0.0, "rear_hip_pitch": math.radians(-19.0),
                 "rear_knee": math.radians(-34.0), "rear_foot_roll": 0.0}


def tail_near_limit_late(env: ManagerBasedRlEnv, after_s: float, margin: float = 0.15,
                         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """Sum over tail joints of how far (rad) they sit inside `margin` of a joint limit, after after_s.
  r90 parked its tail against four limits (swung 95 deg to one side)."""
  asset = env.scene[asset_cfg.name]
  ids = [i for i, n in enumerate(asset.joint_names) if n.startswith("rear_")]
  q = asset.data.joint_pos[:, ids]
  lim = asset.data.soft_joint_pos_limits[:, ids]
  d = torch.minimum(q - lim[..., 0], lim[..., 1] - q)
  late = env.episode_length_buf.float() * env.step_dt > after_s
  return (margin - d).clamp(min=0.0).sum(dim=1) * late.float()


def tail_load_late(env: ManagerBasedRlEnv, sensor_name: str, after_s: float, share: float,
                   asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """Tail ground force above `share` of the robot's weight, as a share of the weight, after after_s:
  the tail may brush the ground but not carry the robot."""
  f = env.scene[sensor_name].data.force[:, 2].norm(dim=-1)
  asset = env.scene[asset_cfg.name]
  w = float(asset.data.default_mass.sum(dim=-1)[0]) * 9.81 if hasattr(asset.data, "default_mass") else 7.66
  late = env.episode_length_buf.float() * env.step_dt > after_s
  return (f / w - share).clamp(min=0.0) * late.float()


def tail_pose_l1_late(env: ManagerBasedRlEnv, after_s: float, target_pose: dict,
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """Sum of |tail joint - target| (rad) after after_s: pulls the tail from any distance (r93's
  exp(-err/0.15^2) pose pay was ~0 with the tail 100 deg away, so it never moved it)."""
  asset = env.scene[asset_cfg.name]
  ids = [i for i, n in enumerate(asset.joint_names) if n in target_pose]
  t = torch.tensor([target_pose[asset.joint_names[i]] for i in ids], device=env.device)
  late = env.episode_length_buf.float() * env.step_dt > after_s
  return (asset.data.joint_pos[:, ids] - t).abs().sum(dim=1) * late.float()


def trunk_tilt_late(env: ManagerBasedRlEnv, after_s: float, free_deg: float = 5.0,
                    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """Trunk tilt from vertical beyond free_deg (rad), after after_s. r94 met its CoM target by
  leaning the trunk 20 deg sideways and 27 deg back."""
  g = env.scene[asset_cfg.name].data.projected_gravity_b
  tilt = torch.acos((-g[:, 2]).clamp(-1.0, 1.0))
  late = env.episode_length_buf.float() * env.step_dt > after_s
  return (tilt - math.radians(free_deg)).clamp(min=0.0) * late.float()


def leg_asymmetry_late(env: ManagerBasedRlEnv, after_s: float,
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """Sum of |left - right| (rad) over hip pitch, knee and ankle pitch (same sign on both sides in
  the two-leg keyframe), after after_s: no more one bent knee and one straight (r68-r94)."""
  a = env.scene[asset_cfg.name]
  n = a.joint_names
  pairs = [(n.index(f"left_{j}"), n.index(f"right_{j}")) for j in ("hip_pitch", "knee", "ankle_pitch")]
  q = a.data.joint_pos
  d = sum((q[:, l] - q[:, r]).abs() for l, r in pairs)
  late = env.episode_length_buf.float() * env.step_dt > after_s
  return d * late.float()


def two_feet_down(env: ManagerBasedRlEnv, sensor_name: str, after_s: float) -> torch.Tensor:
  """1 while both main feet are down after after_s (the tail may touch too)."""
  late = env.episode_length_buf.float() * env.step_dt > after_s
  f = env.scene[sensor_name].data.found > 0
  return (f[:, 0] & f[:, 1] & late).float()


def com_over_feet_late(env: ManagerBasedRlEnv, after_s: float, target: float, std: float,
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=("left_sole", "right_sole"))
                       ) -> torch.Tensor:
  """exp(-(dx - target)^2 / std^2), dx = the robot's CoM ahead of the mid-point of the two main soles
  along the trunk heading (horizontal), after after_s. r90 stood with the CoM 1.1 cm behind."""
  a = env.scene[asset_cfg.name]
  com = a.data.data.subtree_com[:, a.data.indexing.root_body_id]
  mid = a.data.site_pos_w[:, asset_cfg.site_ids].mean(dim=1)
  from mjlab.utils.lab_api.math import quat_apply
  fwd = quat_apply(a.data.root_link_quat_w, torch.tensor([1.0, 0.0, 0.0], device=env.device).expand_as(com))
  fwd[:, 2] = 0.0
  fwd = fwd / fwd.norm(dim=1, keepdim=True).clamp(min=1e-6)
  dx = ((com - mid) * fwd).sum(dim=1)
  late = env.episode_length_buf.float() * env.step_dt > after_s
  return torch.exp(-torch.square(dx - target) / std**2) * late.float()


def com_ahead(env: ManagerBasedRlEnv,
              asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", site_names=("left_sole", "right_sole"))) -> torch.Tensor:
  """dx of com_over_feet_late (m), for the eval."""
  a = env.scene[asset_cfg.name]
  com = a.data.data.subtree_com[:, a.data.indexing.root_body_id]
  mid = a.data.site_pos_w[:, asset_cfg.site_ids].mean(dim=1)
  from mjlab.utils.lab_api.math import quat_apply
  fwd = quat_apply(a.data.root_link_quat_w, torch.tensor([1.0, 0.0, 0.0], device=env.device).expand_as(com))
  fwd[:, 2] = 0.0
  fwd = fwd / fwd.norm(dim=1, keepdim=True).clamp(min=1e-6)
  return ((com - mid) * fwd).sum(dim=1)


def tripod_standup_flat_env_cfg(play: bool = False, late_tail: bool = False,
                                tail_pose: bool = False, tail_still: bool = False,
                                rough: bool = False, r93: bool = False, r94: bool = False,
                                r97: bool = False) -> ManagerBasedRlEnvCfg:
  """late_tail (r68): r66 learned to stand tall on three legs, tail down all episode. Tail down
  after the ramp costs x5 more, and two feet down with the tail up pays.
  tail_pose (r83): r68 stood up but held the tail swung to one side; after the ramp the tail
  joints are pulled to the two-leg keyframe (tail folded up behind the trunk).
  tail_still (r90): r83 held that pose but the tail foot kept flapping (rear_foot_roll 11 deg,
  0.36 rad/s RMS); after the ramp tail joint speed costs, the foot roll x4, and its pose pull is
  tighter.
  rough (r92): stand up on uneven ground (rough_standup.py): bumps, steps, slopes, waves with a
  terrain curriculum; heights from the patch origin; dropped 2 cm higher so no foot starts inside
  a bump.
  r93: the user's tail (TAIL_POSE_R93, two-way tail knee model), pulled harder; tail joints near a
  limit cost; the tail may brush the ground (no tail-down costs, two feet down pays) but carrying
  over 15 % of the weight costs; the CoM is paid for sitting over the two soles.
  r94: r93 + an L1 pull on the tail joints to the target and a wider pose pay (std 0.5).
  r97: r94 + trunk upright (tilt beyond 5 deg costs), trunk height held tighter (std 2 cm) and the
  two legs symmetric (hip pitch, knee, ankle)."""
  cfg = tripod_biped_flat_env_cfg(play=play)
  cfg.episode_length_s = 5.0

  # -- start in the SPIDER stance: joints, and the root at the SPIDER height
  cfg.events["reset_robot_joints"] = EventTermCfg(
    func=reset_joints_to, mode="reset", params={"joint_pos": dict(SPIDER_STATE.joint_pos)})
  dz = SPIDER_STATE.pos[2] - (TRUNK_HEIGHT + 0.005)
  cfg.events["reset_base"].params["pose_range"].update({"z": (dz, dz + 0.003)})
  cfg.events.pop("push_robot", None)
  # SPIDER and the two-leg pose differ by up to 2 rad (hip pitch, hip yaw): jumping the targets
  # tips the robot over (smoke test: every episode fell within 0.3 s). The action offset moves
  # from the reset pose to the two-leg pose over RAMP_S; the policy adds its residual on top.
  cfg.actions["joint_pos"] = ramped(cfg.actions["joint_pos"], alpha=ACTION_ALPHA, ramp_s=RAMP_S)

  # -- stand still: zero commands
  tw = cfg.commands["twist"]
  tw.ranges.lin_vel_x = tw.ranges.lin_vel_y = tw.ranges.ang_vel_z = (0.0, 0.0)
  tw.rel_standing_envs = 1.0
  cfg.curriculum.pop("command_vel", None)

  # -- rewards: no stepping terms; reach the two-leg height, tail off the ground
  for k in ("gait_contact", "step_cycle", "stance_too_long", "progress", "micro_hop"):
    cfg.rewards.pop(k, None)
  cfg.rewards["base_height"].weight = 3.0
  cfg.rewards["base_height"].params["std"] = 0.04
  cfg.rewards["tail_contact"].weight = -2.0
  cfg.rewards["base_vertical_vel"].weight = -1.0  # rising is the point; only discourage jumps

  if late_tail:
    from mjlab.managers.reward_manager import RewardTermCfg
    feet = cfg.rewards["tail_contact"].params["sensor_name"]
    cfg.rewards["tail_contact"].weight = -0.5  # early: the tail may stay down while rising
    cfg.rewards["tail_down_late"] = RewardTermCfg(
      func=tail_down_late, weight=-10.0, params={"sensor_name": feet, "after_s": RAMP_S})
    cfg.rewards["two_leg_stance"] = RewardTermCfg(
      func=two_leg_stance, weight=4.0, params={"sensor_name": feet, "after_s": RAMP_S})

  if tail_pose:
    from mjlab.managers.reward_manager import RewardTermCfg
    cfg.rewards["tail_pose_late"] = RewardTermCfg(
      func=tail_pose_late, weight=3.0, params={"after_s": RAMP_S, "std": 0.25})

  if tail_still:
    from mjlab.managers.reward_manager import RewardTermCfg
    cfg.rewards["tail_pose_late"].params["std"] = 0.15
    cfg.rewards["tail_vel_late"] = RewardTermCfg(
      func=tail_vel_late, weight=-0.5, params={"after_s": RAMP_S})

  if r93:
    from mjlab.managers.reward_manager import RewardTermCfg
    feet = cfg.rewards["tail_contact"].params["sensor_name"]
    for k in ("tail_contact", "tail_down_late", "two_leg_stance"):
      cfg.rewards.pop(k, None)
    cfg.rewards["two_feet_down"] = RewardTermCfg(
      func=two_feet_down, weight=4.0, params={"sensor_name": feet, "after_s": RAMP_S})
    cfg.rewards["tail_pose_late"] = RewardTermCfg(
      func=tail_pose_late, weight=5.0, params={"after_s": RAMP_S, "std": 0.15, "target_pose": TAIL_POSE_R93})
    cfg.rewards["tail_near_limit"] = RewardTermCfg(
      func=tail_near_limit_late, weight=-10.0, params={"after_s": RAMP_S})
    cfg.rewards["tail_load"] = RewardTermCfg(
      func=tail_load_late, weight=-20.0, params={"sensor_name": feet, "after_s": RAMP_S, "share": 0.15})
    cfg.rewards["com_over_feet"] = RewardTermCfg(
      func=com_over_feet_late, weight=3.0, params={"after_s": RAMP_S, "target": 0.003, "std": 0.008,
                                                    "asset_cfg": SceneEntityCfg("robot", site_names=("left_sole", "right_sole"))})

  if r94:
    from mjlab.managers.reward_manager import RewardTermCfg
    cfg.rewards["tail_pose_late"].params["std"] = 0.5
    cfg.rewards["tail_pose_l1"] = RewardTermCfg(
      func=tail_pose_l1_late, weight=-1.0, params={"after_s": RAMP_S, "target_pose": TAIL_POSE_R93})

  if r97:
    from mjlab.managers.reward_manager import RewardTermCfg
    cfg.rewards["trunk_tilt"] = RewardTermCfg(func=trunk_tilt_late, weight=-5.0, params={"after_s": RAMP_S})
    cfg.rewards["leg_asymmetry"] = RewardTermCfg(func=leg_asymmetry_late, weight=-1.0, params={"after_s": RAMP_S})
    cfg.rewards["base_height"].params["std"] = 0.02

  if rough:
    from mjlab.managers.curriculum_manager import CurriculumTermCfg
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab_tripod.tasks import rough_standup as rs
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = rs.rough_terrain_generator()
    cfg.scene.terrain.max_init_terrain_level = 2
    cfg.events["reset_base"].params["pose_range"].update({"z": (dz + 0.02, dz + 0.023)})
    hb = cfg.rewards["base_height"]
    cfg.rewards["base_height"] = RewardTermCfg(func=rs.base_height_rel, weight=hb.weight, params=dict(hb.params))
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
      func=rs.terrain_levels_standup, params={"sensor_name": "feet_ground_contact"})

  # -- terminations: the start is below the biped's 'too low' line
  cfg.terminations.pop("too_low", None)
  return cfg
