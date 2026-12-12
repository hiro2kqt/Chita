"""Reach-by-imitation task config (imitate.py).

Built on the reach task (SPIDER stance, zero velocity command, filtered
actions, smoothness and anti-bounce terms); the reach command and its reward
are replaced by the key-pose reference and three tracking terms. Meant for the
t_foot experiment model (TRIPOD_MODEL=.../experiments/t_foot/robot.xml), whose
rear T bar makes the two-foot poses statically stable.

Keyframes: IMITATE_KEYFRAMES, default robots/tripod/experiments/t_foot/reach_keyframes.json
(from scripts/reach_keyframes.py --model .../t_foot/scene.xml).
"""

import os
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp

from mjlab_tripod.robot import SOLE_SITES
from mjlab_tripod.tasks import imitate
from mjlab_tripod.tasks.reach_env_cfg import tripod_reach_flat_env_cfg

REPO = Path(__file__).resolve().parents[4]
KEYFRAMES = os.environ.get("IMITATE_KEYFRAMES",
                           str(REPO / "robots/tripod/experiments/t_foot/reach_keyframes.json"))


def tripod_imitate_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = tripod_reach_flat_env_cfg(play=play)
  cfg.commands.pop("reach")
  traj_s = sum(s for _, s, _ in imitate.SEGMENTS)
  cfg.commands["imitate"] = imitate.ImitateCommandCfg(
    resampling_time_range=(traj_s, traj_s), keyframes=KEYFRAMES)
  cfg.episode_length_s = 2 * traj_s

  for group in ("actor", "critic"):
    terms = cfg.observations[group].terms
    terms.pop("reach_command", None)
    terms["imitate_command"] = ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "imitate"})

  feet = "feet_ground_contact"
  cfg.rewards.pop("reach", None)
  cfg.rewards["imitate_joints"] = RewardTermCfg(
    func=imitate.imitate_joints, weight=3.0, params={"command_name": "imitate", "std": 0.2})
  cfg.rewards["imitate_trunk"] = RewardTermCfg(
    func=imitate.imitate_trunk, weight=1.0, params={"command_name": "imitate"})
  cfg.rewards["imitate_contacts"] = RewardTermCfg(
    func=imitate.imitate_contacts, weight=1.0, params={"command_name": "imitate", "sensor_name": feet})
  cfg.rewards["stance_slip"] = RewardTermCfg(
    func=imitate.stance_slip, weight=-20.0,
    params={"sensor_name": feet,
            "asset_cfg": SceneEntityCfg("robot", site_names=SOLE_SITES, preserve_order=True)})
  return cfg


# -- walk by imitation (walk_imitate.py): follow the tri_walk.py crawl --------------------
WALK_KEYFRAMES = os.environ.get(
  "WALK_KEYFRAMES", str(REPO / "robots/tripod/experiments/t_foot_ankle_light_noyaw/walk_keyframes.json"))


def tripod_walk_imitate_flat_env_cfg(play: bool = False, v2: bool = False, v3: bool = False) -> ManagerBasedRlEnvCfg:
  import json

  from mjlab_tripod.tasks import walk_imitate

  cfg = tripod_reach_flat_env_cfg(play=play)
  cfg.commands.pop("reach")
  traj_s = sum(s["secs"] for s in json.loads(Path(WALK_KEYFRAMES).read_text())["segments"])
  cfg.commands["walk"] = walk_imitate.WalkCommandCfg(
    resampling_time_range=(traj_s + 1.0, traj_s + 1.0), keyframes=WALK_KEYFRAMES)
  cfg.episode_length_s = traj_s + 1.0

  for group in ("actor", "critic"):
    terms = cfg.observations[group].terms
    terms.pop("reach_command", None)
    terms["walk_command"] = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "walk"})

  feet = "feet_ground_contact"
  cfg.rewards.pop("reach", None)
  cmd = {"command_name": "walk"}
  cfg.rewards["walk_joints"] = RewardTermCfg(func=walk_imitate.walk_joints, weight=3.0, params={**cmd, "std": 0.2})
  cfg.rewards["walk_trunk"] = RewardTermCfg(func=walk_imitate.walk_trunk, weight=1.0, params=cmd)
  cfg.rewards["walk_position"] = RewardTermCfg(func=walk_imitate.walk_position, weight=2.0, params={**cmd, "std": 0.03})
  cfg.rewards["walk_heading"] = RewardTermCfg(func=walk_imitate.walk_heading, weight=0.5, params=cmd)
  cfg.rewards["walk_contacts"] = RewardTermCfg(
    func=walk_imitate.walk_contacts, weight=1.0, params={**cmd, "sensor_name": feet})
  cfg.rewards["stance_slip"] = RewardTermCfg(
    func=imitate.stance_slip, weight=-20.0,
    params={"sensor_name": feet,
            "asset_cfg": SceneEntityCfg("robot", site_names=SOLE_SITES, preserve_order=True)})
  cfg.rewards.pop("yaw_rate_error", None)  # the heading term covers it
  if v2:
    # r36: r35 stood still (position std 3 cm paid ~0 until the trunk was nearly on the
    # reference; standing kept 89 % of the contact reward). Wider position term, a lift
    # term paid only when the reference foot is up and really >= 1 cm off the ground.
    cfg.rewards["walk_position"].weight = 3.0
    cfg.rewards["walk_position"].params["std"] = 0.08
    cfg.rewards["walk_lift"] = RewardTermCfg(
      func=walk_imitate.walk_lift, weight=4.0, params={**cmd, "sensor_name": feet})
  if v3:
    # r37: r35/r36 inherited the crawl reset (xy +-20 cm, yaw +-pi), while walk_position
    # and walk_heading compare against a fixed path from the env origin heading +x: a
    # robot spawned turned could not earn them. Spawn on the reference start pose.
    cfg.events["reset_base"].params["pose_range"].update({"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (-0.05, 0.05)})
  return cfg
