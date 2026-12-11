"""Reach task config: stand in the SPIDER stance, balance on two feet, reach out the third.

See reach.py for the command and the reward. No walking: the velocity command
is held at zero and every walking term is dropped. Kept from the crawl task:
the SPIDER pose and action offset, smoothness and anti-bounce terms, the
low-pass action filter, self-collision and body-ground costs.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp

from mjlab_tripod.robot import SOLE_SITES
from mjlab_tripod.tasks import reach
from mjlab_tripod.tasks import rewards as crawl_rewards
from mjlab_tripod.tasks.actions import filtered
from mjlab_tripod.tasks.crawl_env_cfg import tripod_crawl_flat_env_cfg

ACTION_ALPHA = 0.5
WALK_TERMS = ("track_linear_velocity", "track_angular_velocity", "yaw_progress", "progress",
              "gait_contact", "air_time", "foot_swing_height", "foot_clearance", "foot_slip")


def tripod_reach_flat_env_cfg(play: bool = False, finetune: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = tripod_crawl_flat_env_cfg(play=play)

  # -- commands: no walking; the reach command
  twist = cfg.commands["twist"]
  twist.ranges.lin_vel_x = (0.0, 0.0)
  twist.ranges.lin_vel_y = (0.0, 0.0)
  twist.ranges.ang_vel_z = (0.0, 0.0)
  twist.rel_standing_envs = 1.0
  twist.rel_forward_envs = 0.0
  cfg.curriculum.pop("command_vel", None)
  cfg.commands["reach"] = reach.ReachCommandCfg(resampling_time_range=(4.0, 6.0))

  # -- actions
  cfg.actions["joint_pos"] = filtered(cfg.actions["joint_pos"], alpha=ACTION_ALPHA)

  # -- observations: reach command instead of the gait clock
  for group in ("actor", "critic"):
    terms = cfg.observations[group].terms
    terms.pop("gait_clock", None)
    terms["reach_command"] = ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "reach"})

  # -- rewards
  for name in WALK_TERMS:
    cfg.rewards.pop(name, None)
  feet = "feet_ground_contact"
  cfg.rewards["reach"] = RewardTermCfg(
    func=reach.reach_cycle, weight=1.0,
    params={"sensor_name": feet, "command_name": "reach",
            "asset_cfg": SceneEntityCfg("robot", site_names=SOLE_SITES, preserve_order=True),
            # r28: shift pays 3x, and a lift pays from 7 cm short of the line,
            # tightening to 2 cm over 1500 iterations
            "w_shift": 3.0, "hold_within_start": 0.07, "hold_within": 0.02,
            # env steps; a resumed run keeps its step counter (r28 resumed at 1000)
            "hold_ramp_steps": (0, 1) if play else ((1000 * 24, 2500 * 24) if finetune else (0, 1500 * 24))})
  # r27: no pose pull. Shifting the hips 5-6 cm over two planted feet and reaching
  # the third far out is exactly a large departure from the SPIDER pose.
  cfg.rewards.pop("pose", None)
  cfg.rewards["base_vertical_vel"].weight = -5.0  # r25-r26: -10; the shift lowers the trunk a little
  # -2 in r25 with an early-landing cost: every try to lift cost more than standing.
  cfg.rewards["micro_hop"] = RewardTermCfg(
    func=crawl_rewards.micro_hop, weight=-0.5, params={"sensor_name": feet, "min_air": 0.15})
  cfg.rewards["joint_speed_excess"] = RewardTermCfg(
    func=crawl_rewards.joint_speed_excess, weight=-0.1, params={"limit": 3.0})
  cfg.rewards["yaw_rate_error"] = RewardTermCfg(
    func=crawl_rewards.yaw_rate_error, weight=-0.3, params={"command_name": "twist"})  # r26: -1
  cfg.rewards["flat_feet"] = RewardTermCfg(
    func=crawl_rewards.flat_feet, weight=0.3,
    params={"sensor_name": feet, "std": 0.2,
            "asset_cfg": SceneEntityCfg("robot", body_names=("left_foot", "right_foot"))})
  return cfg
