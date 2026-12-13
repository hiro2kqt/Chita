"""Tripod 3-leg crawl: velocity tracking in the SPIDER stance, flat ground.

Built on mjlab's shared velocity task (the same base as its Go1 task), scaled
down for a 0.77 kg, 18 cm robot whose servos top out near 1 Nm. The default
joint pose (what the posture reward pulls toward) is the SPIDER keyframe, so
the policy is asked to crawl on all three legs, not to stand up on two.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RingPatternCfg, TerrainHeightSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from mjlab_tripod.robot import FOOT_GEOMS, SOLE_SITES, TRUNK, get_tripod_robot_cfg
from mjlab_tripod.tasks import rewards as crawl_rewards

# Speeds for a robot this size (m/s, rad/s). The hip-swing bound on foot speed
# is ~1.25 m/s; a static-ish crawl is far slower.
LIN_X = (-0.10, 0.15)
LIN_Y = (-0.06, 0.06)
YAW = (-0.5, 0.5)
LIN_X_LATE = (-0.15, 0.25)  # unlocked by the command curriculum
YAW_LATE = (-0.8, 0.8)

ACTION_SCALE = 0.3  # rad per unit action, around the SPIDER pose
FOOT_CLEARANCE = 0.025  # m, swing foot height target


def tripod_crawl_flat_env_cfg(play: bool = False, finetune: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_velocity_env_cfg()

  # -- simulation (contact settings as mjlab's Go1 flat task)
  cfg.sim.mujoco.cone = "elliptic"
  cfg.sim.mujoco.impratio = 10
  cfg.sim.njmax = 300
  cfg.sim.nconmax = None
  cfg.sim.contact_sensor_maxmatch = 64

  # -- scene: robot on a plane
  cfg.scene.entities = {"robot": get_tripod_robot_cfg()}
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.scene.extent = 1.0

  # Sensors: drop the body terrain scan (flat), wire the foot height scan to
  # the soles, add foot contact and self-collision sensors.
  sensors = [s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"]
  for s in sensors:
    if s.name == "foot_height_scan":
      assert isinstance(s, TerrainHeightSensorCfg)
      s.frame = tuple(ObjRef(type="site", name=n, entity="robot") for n in SOLE_SITES)
      s.pattern = RingPatternCfg.single_ring(radius=0.015, num_samples=4)
  feet_contact = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=FOOT_GEOMS, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern=TRUNK, entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern=TRUNK, entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  body_ground = ContactSensorCfg(
    name="body_ground_touch",
    primary=ContactMatch(mode="geom", pattern=("body_collision",), entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = tuple(sensors) + (feet_contact, self_collision, body_ground)

  # -- observations: no terrain scan on flat ground
  for group in ("actor", "critic"):
    cfg.observations[group].terms.pop("height_scan", None)
    cfg.observations[group].terms["gait_clock"] = ObservationTermCfg(func=crawl_rewards.gait_clock)

  # -- actions: joint targets around the SPIDER pose
  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.scale = ACTION_SCALE

  # -- commands
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.ranges.lin_vel_x = LIN_X
  twist.ranges.lin_vel_y = LIN_Y
  twist.ranges.ang_vel_z = YAW

  # -- events (domain randomisation), scaled to the robot
  cfg.events["reset_base"].params["pose_range"].update({"x": (-0.2, 0.2), "y": (-0.2, 0.2), "z": (0.0, 0.01)})
  cfg.events["push_robot"].params["velocity_range"] = {
    "x": (-0.2, 0.2), "y": (-0.2, 0.2), "z": (-0.1, 0.1),
    "roll": (-0.3, 0.3), "pitch": (-0.3, 0.3), "yaw": (-0.5, 0.5),
  }
  cfg.events["foot_friction"].params["asset_cfg"] = SceneEntityCfg("robot", geom_names=FOOT_GEOMS)
  cfg.events["foot_friction"].params["ranges"] = (0.4, 1.2)
  cfg.events["base_com"].params["asset_cfg"].body_names = (TRUNK,)
  cfg.events["base_com"].params["ranges"] = {0: (-0.01, 0.01), 1: (-0.01, 0.01), 2: (-0.01, 0.01)}

  # -- rewards
  # Tracking (v3). History, both on 2026-12-10:
  #  vast_v1: mjlab terms, std 0.1 -> standing still scored ~57%, robot stood.
  #  vast_v2: std 0.05 + per-step air-time pay -> robot stepped in place and
  #  spun; tracking ~0 because mjlab folds bounce and roll/pitch rates into it.
  # v3: xy/yaw-only tracking, a linear progress term, air time paid at landing.
  cmd = {"command_name": "twist"}
  cfg.rewards["track_linear_velocity"] = RewardTermCfg(
    func=crawl_rewards.track_lin_xy, weight=2.0, params={"std": 0.075, **cmd})
  # v5: v4 tracked yaw poorly (0.48 of 1): double the weight, add yaw progress.
  cfg.rewards["track_angular_velocity"] = RewardTermCfg(
    func=crawl_rewards.track_yaw, weight=2.0, params={"std": 0.3, **cmd})
  cfg.rewards["yaw_progress"] = RewardTermCfg(func=crawl_rewards.yaw_progress, weight=1.0, params=cmd)
  cfg.rewards["progress"] = RewardTermCfg(func=crawl_rewards.progress, weight=1.5, params=cmd)
  # v6 (2026-12-10): free the posture, keep the body smooth. The trunk may lean
  # up to ~17 deg at no cost (was: pulled level all the time); roll/pitch rate
  # and angular acceleration cost more, so any lean is reached smoothly.
  cfg.rewards["upright"] = RewardTermCfg(
    func=crawl_rewards.upright_deadband, weight=1.0, params={"limit_deg": 17.0})
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = (TRUNK,)
  cfg.rewards["body_ang_vel"].weight = -0.2
  cfg.rewards["body_ang_acc"] = RewardTermCfg(func=crawl_rewards.body_ang_acc, weight=-2.0e-4)
  cfg.rewards["angular_momentum"].weight = 0.0
  feet = {"sensor_name": "feet_ground_contact"}
  cfg.rewards["air_time"] = RewardTermCfg(
    func=crawl_rewards.landing_air_time, weight=1.0,
    params={**feet, **cmd, "threshold": 0.12})
  # v4 (2026-12-10): v3 moved by vibrating its legs at 10-25 Hz. A gait clock
  # sets the rhythm (crawl, one leg up at a time); smoothness terms are back up.
  # v6: same clock and timing, any leg order (v5 turned right at 12-18% vs left
  # 43-54%, likely from the fixed left -> rear -> right order).
  cfg.rewards["gait_contact"] = RewardTermCfg(
    func=crawl_rewards.swing_slots, weight=1.0, params={**feet, **cmd})
  cfg.rewards["pose"].weight = 0.2
  cfg.rewards["foot_clearance"].weight = -0.5
  cfg.rewards["action_rate_l2"].weight = -0.1
  cfg.rewards["joint_acc"] = RewardTermCfg(func=envs_mdp.joint_acc_l2, weight=-1.0e-6)
  # No jumping: penalise two or three feet up at once and body bounce.
  cfg.rewards["feet_airborne"] = RewardTermCfg(
    func=crawl_rewards.feet_airborne, weight=-1.0, params=feet)
  cfg.rewards["base_vertical_vel"] = RewardTermCfg(func=crawl_rewards.base_vertical_vel, weight=-5.0)
  # Posture: stay near the SPIDER stance; looser while moving.
  hips = r".*_(hip_yaw|hip_roll|foot_roll)"  # foot_roll: the 5-servo tail (t_foot_ankle models)
  legs = r".*_(hip_pitch|knee|ankle_pitch)"
  cfg.rewards["pose"].params["std_standing"] = {hips: 0.1, legs: 0.15}
  cfg.rewards["pose"].params["std_walking"] = {hips: 0.5, legs: 0.8}  # v6: was 0.3 / 0.5
  cfg.rewards["pose"].params["std_running"] = {hips: 0.5, legs: 0.8}
  cfg.rewards["pose"].params["walking_threshold"] = 0.02
  cfg.rewards["pose"].params["running_threshold"] = 0.5
  for name in ("foot_clearance", "foot_swing_height"):
    cfg.rewards[name].params["target_height"] = FOOT_CLEARANCE
  # v5: v4 swung its feet only ~3 mm high (target 25 mm); landing peak-height
  # error now costs as much as a missed step.
  cfg.rewards["foot_swing_height"].weight = -1.5
  for name in ("foot_clearance", "foot_slip"):
    cfg.rewards[name].params["asset_cfg"].site_names = SOLE_SITES
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost, weight=-0.1, params={"sensor_name": self_collision.name})
  cfg.rewards["body_ground"] = RewardTermCfg(
    func=mdp.self_collision_cost, weight=-0.5, params={"sensor_name": body_ground.name})

  # -- terminations: no terrain bounds on a plane
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.terminations["fell_over"] = TerminationTermCfg(
    func=mdp.bad_orientation, params={"limit_angle": math.radians(60.0)})

  # -- curriculum: no terrain levels; speed stages sized for this robot
  cfg.curriculum.pop("terrain_levels", None)
  cfg.curriculum["command_vel"] = CurriculumTermCfg(
    func=mdp.commands_vel,
    params={
      "command_name": "twist",
      "velocity_stages": [
        {"step": 0, "lin_vel_x": LIN_X, "ang_vel_z": YAW},
        {"step": 1500 * 24, "lin_vel_x": LIN_X_LATE, "ang_vel_z": YAW_LATE},
      ],
    },
  )

  # -- viewer
  cfg.viewer.body_name = TRUNK
  cfg.viewer.distance = 0.6
  cfg.viewer.elevation = -20.0

  if finetune:
    # Continue from a trained checkpoint: full command ranges from the start
    # (the curriculum counter restarts at 0 on resume) and no forward-only envs,
    # so every resampled command can include turning.
    cfg.curriculum.pop("command_vel", None)
    twist.ranges.lin_vel_x = LIN_X_LATE
    twist.ranges.ang_vel_z = YAW_LATE
    twist.rel_forward_envs = 0.0

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    twist.ranges.lin_vel_x = LIN_X_LATE
    twist.ranges.ang_vel_z = YAW_LATE
  return cfg
