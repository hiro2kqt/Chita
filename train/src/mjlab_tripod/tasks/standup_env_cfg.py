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


def tripod_standup_flat_env_cfg(play: bool = False, late_tail: bool = False) -> ManagerBasedRlEnvCfg:
  """late_tail (r68): r66 learned to stand tall on three legs, tail down all episode. Tail down
  after the ramp costs x5 more, and two feet down with the tail up pays."""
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

  # -- terminations: the start is below the biped's 'too low' line
  cfg.terminations.pop("too_low", None)
  return cfg
