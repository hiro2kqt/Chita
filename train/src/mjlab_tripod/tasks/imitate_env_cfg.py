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


def tripod_walk_imitate_flat_env_cfg(play: bool = False, v2: bool = False, v3: bool = False,
                                     v4: bool = False, v5: bool = False,
                                     rough: bool = False, tail: bool = False,
                                     straight: bool = False, heading: bool = False,
                                     spin: bool = False, heading_sq: bool = False,
                                     loose_joints: bool = False, heading_obs: bool = False,
                                     lat_sq: bool = False, omni: bool = False,
                                     free_speed: bool = False) -> ManagerBasedRlEnvCfg:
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
  if v4:
    # r38/r39: reference from tri_walk (stride 80, knee pull 0.3) looping one steady cycle, so
    # episodes run past the reference; targets in each robot's spawn frame (random yaw kept,
    # r36 beat r37); tail lifts pay double; knock-knee penalty; friction around the 1.3 soles;
    # the actor only sees what the robot measures (no base linear velocity, no twist command).
    walk = cfg.commands["walk"]
    walk.loop, walk.spawn_frame = True, True
    cfg.episode_length_s = 40.0
    walk.resampling_time_range = (cfg.episode_length_s + 1.0, cfg.episode_length_s + 1.0)
    cfg.rewards["walk_lift"].params["foot_weights"] = (1.0, 1.0, 2.0)
    cfg.rewards["knee_inward"] = RewardTermCfg(func=walk_imitate.walk_knee_inward, weight=-0.5, params=cmd)
    cfg.events["foot_friction"].params["ranges"] = (0.8, 1.6)
    for term in ("base_lin_vel", "command"):
      cfg.observations["actor"].terms.pop(term, None)
  if v5:
    # r40: r39 drifted right because the looped x1.5 cycle travels 11.5 mm sideways per loop
    # (x1: 2.8 mm); the loop is straightened so the reference runs straight ahead.
    cfg.commands["walk"].loop_straight = True
  if straight:
    # r42: r40 still drifted right 6.5 cm: the loop's heading change (about 0.8 deg per cycle)
    # comes off too, and sideways error pays with a 3 cm width (8 cm along the walk).
    cfg.commands["walk"].loop_straight = True
    cfg.commands["walk"].loop_straight_yaw = True
    cfg.rewards["walk_position"].params["lat_std"] = 0.03
  if spin:
    # r44/r45: spin in place (tri_walk --turn reference): each loop turns on by the cycle's
    # heading change instead of moving ahead; the trunk stays near its spawn point.
    cfg.commands["walk"].loop_rotate = True
  if omni:
    # r58: walk in any direction with the body heading held: one tri_walk --dir reference per
    # direction (WALK_OMNI, comma-separated), one picked at random per episode.
    from mjlab_tripod.tasks.walk_multi import MultiWalkCommandCfg
    exp = Path(WALK_KEYFRAMES).parent
    keys = os.environ.get("WALK_OMNI", ",".join(str(exp / f"walk_omni_{d}.json") for d in range(0, 360, 45)))
    cfg.episode_length_s = 40.0
    cfg.commands["walk"] = MultiWalkCommandCfg(resampling_time_range=(41.0, 41.0), keyframes=keys)
  if free_speed:
    # r86: r62 walks at the reference's pace (~21 mm/s) because the position term ties the trunk
    # to the reference point. Along-track position is freed (sideways stays: lateral_sq), the
    # joint pose is looser, and speed along the travel direction pays (0.04 m/s = 1 per second).
    cfg.rewards["walk_position"].weight = 0.0
    cfg.rewards["walk_joints"].weight = 0.5
    cfg.rewards["travel_speed"] = RewardTermCfg(
      func=walk_imitate.walk_travel_speed, weight=25.0, params={**cmd, "cap": 0.06})
  if lat_sq:
    # r56: r54/r55 held their heading but crabbed 11 cm left; a squared sideways cost (-50:
    # 0.5 per step at 10 cm) pulls back at any offset.
    cfg.rewards["lateral_sq"] = RewardTermCfg(func=walk_imitate.walk_lateral_sq, weight=-50.0, params=dict(cmd))
  if heading_obs:
    # r54/r55: the policy sees its heading error (IMU yaw since the start minus the plan).
    for group in ("actor", "critic"):
      cfg.observations[group].terms["heading_err"] = ObservationTermCfg(
        func=walk_imitate.walk_heading_obs, params={"command_name": "walk"})
  if loose_joints:
    # r47: policies track the reference joints to ~0.05 rad and keep turning 20-40 deg; the
    # joint term (3, std 0.2) gets looser (1, std 0.3) so heading and position can win.
    cfg.rewards["walk_joints"].weight = 1.0
    cfg.rewards["walk_joints"].params = {**cfg.rewards["walk_joints"].params, "std": 0.3}
  if heading_sq:
    # r46: every robot so far turned 20-40 deg right over 38 s (that is the drift); a squared
    # heading-error cost keeps a gradient however large the error is.
    cfg.rewards["heading_sq"] = RewardTermCfg(func=walk_imitate.walk_heading_sq, weight=-2.0, params=dict(cmd))
  if heading:
    # r43: r42 still drifted 9 cm; the heading term was weak (0.5, std 0.1 rad): weight 3,
    # std 0.05 rad (3 deg), so a slow yaw creep costs.
    cfg.rewards["walk_heading"].weight = 3.0
    cfg.rewards["walk_heading"].params = {**cfg.rewards["walk_heading"].params, "std": 0.05}  # own dict: shared with walk_trunk
  if tail:
    # r38s/r39s: r38 twisted its tail; the tail's yaw / roll joints pay for speed, 4x more
    # while the tail foot is down than while it swings.
    cfg.rewards["tail_twist"] = RewardTermCfg(
      func=walk_imitate.tail_twist, weight=-0.05,
      params={"sensor_name": feet, "stance_scale": 1.0, "swing_scale": 0.25})
  if rough:
    # r41: uneven ground sized to this robot (feet lift 1-2 cm, plates 60 x 34 mm): a third
    # flat, random bumps up to 8 mm on a 2.5 cm grid, gentle waves up to 1 cm.
    from mjlab.terrains.config import flat, random_rough, wave_terrain
    from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
      size=(3.0, 3.0), border_width=2.0, num_rows=6, num_cols=6, curriculum=False,
      sub_terrains={
        "flat": flat(proportion=0.3),
        "bumps": random_rough(proportion=0.4, noise_range=(0.0, 0.008), noise_step=0.002,
                              horizontal_scale=0.025, vertical_scale=0.001, border_width=0.1),
        "waves": wave_terrain(proportion=0.3, amplitude_range=(0.0, 0.01), num_waves=6,
                              horizontal_scale=0.025, vertical_scale=0.001, border_width=0.1),
      },
      add_lights=True)
  return cfg
