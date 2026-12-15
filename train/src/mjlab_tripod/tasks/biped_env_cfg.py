"""Tripod on two legs: walk upright on the main legs, the rear leg held up as a tail.

Question it answers: can the tripod walk on its two main legs (flat feet,
hip yaw/roll/pitch, knee, ankle pitch; no ankle roll) with the rear leg as a
counterweight that may touch down to catch a fall?

Starts from a two-leg standing keyframe found offline (docs/training_log.md,
"Two-leg stance"): main legs hip pitch 0, knee 0.7, ankle -0.7 (feet flat),
tail hip pitch -2.0, knee 0.65 (pointing back, 12 cm up). In plain MuJoCo with
the servos holding it, this pose stands for 4 s and survives a side push.
Standing up from the crawl stance is not part of this task.

Built on the crawl task (tracking, progress, smoothness, flat ground). Changes:
  - default pose and initial state: the two-leg keyframe; trunk height 0.173 m;
  - gait: an alternating left/right clock replaces the any-order 3-leg slots;
    a step counts only if the foot rose >= 1 cm (step_cycle on the main feet);
  - tail contact costs, both main feet up (a hop) costs, trunk height and
    level are rewarded; an episode ends below 0.12 m (back on all threes);
  - slower commands (a 7 cm stance on two flat feet).
"""

import math

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity import mdp

from mjlab_tripod.tasks import rewards as crawl_rewards
from mjlab_tripod.tasks.actions import filtered
from mjlab_tripod.tasks.crawl_env_cfg import tripod_crawl_flat_env_cfg

STEPS_PER_ITER = 24
GAIT_FREQ = 0.8  # Hz: each foot ~0.44 s to swing
ACTION_ALPHA = 0.5  # joint target low-pass, cutoff ~5.5 Hz at 50 Hz (r17: 0.3)
TRUNK_HEIGHT = 0.173  # m, trunk_base origin in the two-leg keyframe
MIN_HEIGHT = 0.12     # m, below this the robot is back on three legs: reset

BIPED_JOINTS = {
  ".*_hip_yaw": 0.0, ".*_hip_roll": 0.0,
  "(left|right)_hip_pitch": 0.0, "(left|right)_knee": 0.7, "(left|right)_ankle_pitch": -0.7,
  "rear_hip_pitch": -2.0, "rear_knee": 0.65,
  "rear_foot_roll": 0.0,  # only on the 5-servo tail models (regex matches nothing otherwise)
}

LIN_X = (-0.08, 0.12)
LIN_Y = (-0.04, 0.04)
YAW = (-0.5, 0.5)
LIN_X_LATE = (-0.12, 0.20)
LIN_Y_LATE = (-0.06, 0.06)
YAW_LATE = (-0.8, 0.8)
# r63 (fast): fine-tune r57 for speed, forward commands up to 0.35 m/s from the start
LIN_X_FAST = (-0.15, 0.35)


def tripod_biped_flat_env_cfg(play: bool = False, fast: float = 0.0, gait_freq: float = GAIT_FREQ,
                              speed_limit: float = 3.0, lean_deg: float = 0.0, hip_yaw_std: float = 0.0,
                              crouch_low: float = 0.0, flight: bool = False,
                              avg_track: float = 0.0, dash: bool = False, knee_tau: float = 0.0) -> ManagerBasedRlEnvCfg:
  """fast: top forward command in m/s from the start (0: the r57 curriculum). The gait clock stays
  at GAIT_FREQ, so a faster command means longer strides.

  Speed ablations (r69-r75, one factor each; 0 / False keeps the r64 setting):
    lean_deg: nose-down trunk pitch free up to this angle (roll stays limited to 10 deg);
    hip_yaw_std: posture std of the main-leg hip yaw while moving (pelvis rotation; r64: 0.5);
    crouch_low: trunk height free between crouch_low and the keyframe height (r64: pulled to 0.173);
    flight: both main feet may leave the ground (no hop / micro-hop cost, softer bounce cost);
    avg_track: track the xy velocity averaged over this many seconds, not the instantaneous one.

  dash (r87): top-speed probe, not a usable gait. Fixed straight-ahead command, paid linearly for
  forward speed (no tracking), free rhythm (no gait clock), flight allowed, joint speed free up to
  the servo's no-load speed, trunk free to lean 25 deg and crouch to 0.13 m. Still: DC-motor servo
  model, falls end the episode, no foot slip, tail off the ground, heading held.
  """
  cfg = tripod_crawl_flat_env_cfg(play=play)

  # -- robot: start in the two-leg keyframe (also the action offset and pose target)
  robot = cfg.scene.entities["robot"]
  assert isinstance(robot, EntityCfg)
  robot.init_state = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, TRUNK_HEIGHT + 0.005), joint_pos=dict(BIPED_JOINTS), joint_vel={".*": 0.0})

  # -- actions: low-pass filtered joint targets (actions.py; r14 tapped its feet at 7 Hz)
  cfg.actions["joint_pos"] = filtered(cfg.actions["joint_pos"], alpha=ACTION_ALPHA)

  # -- commands
  twist = cfg.commands["twist"]
  twist.ranges.lin_vel_x = LIN_X_LATE if play else LIN_X
  twist.ranges.lin_vel_y = LIN_Y_LATE if play else LIN_Y
  twist.ranges.ang_vel_z = YAW_LATE if play else YAW
  if not play:
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {"step": 0, "lin_vel_x": LIN_X, "lin_vel_y": LIN_Y, "ang_vel_z": YAW},
      {"step": 1500 * STEPS_PER_ITER, "lin_vel_x": LIN_X_LATE, "lin_vel_y": LIN_Y_LATE,
       "ang_vel_z": YAW_LATE},
    ]
  if fast:
    lx = (LIN_X_FAST[0], fast)
    twist.ranges.lin_vel_x, twist.ranges.lin_vel_y, twist.ranges.ang_vel_z = lx, LIN_Y_LATE, YAW_LATE
    if not play:
      cfg.curriculum["command_vel"].params["velocity_stages"] = [
        {"step": 0, "lin_vel_x": lx, "lin_vel_y": LIN_Y_LATE, "ang_vel_z": YAW_LATE}]

  # -- rewards
  feet = cfg.rewards["foot_slip"].params["sensor_name"]
  cmd = {"command_name": "twist"}
  # Gait: alternating two-leg clock instead of the three-leg slots.
  cfg.rewards["gait_contact"] = RewardTermCfg(
    func=crawl_rewards.biped_gait, weight=1.0, params={"sensor_name": feet, **cmd})
  cfg.rewards["feet_airborne"] = RewardTermCfg(
    func=crawl_rewards.main_feet_airborne, weight=-1.0, params={"sensor_name": feet})
  cfg.rewards["step_cycle"] = RewardTermCfg(
    func=crawl_rewards.step_cycle, weight=2.0,
    params={"sensor_name": feet, "height_sensor_name": "foot_height_scan",
            "min_height": 0.010, "feet": (0, 1), **cmd})
  cfg.rewards["tail_contact"] = RewardTermCfg(
    func=crawl_rewards.tail_contact, weight=-1.0, params={"sensor_name": feet})
  cfg.rewards["base_height"] = RewardTermCfg(
    func=crawl_rewards.base_height, weight=1.0, params={"target": TRUNK_HEIGHT, "std": 0.025})
  cfg.rewards["upright"].params["limit_deg"] = 10.0
  if lean_deg:
    cfg.rewards["upright"] = RewardTermCfg(
      func=crawl_rewards.upright_pitch_band, weight=cfg.rewards["upright"].weight,
      params={"forward_deg": lean_deg, "limit_deg": 10.0})
  if crouch_low:
    cfg.rewards["base_height"] = RewardTermCfg(
      func=crawl_rewards.base_height_band, weight=1.0,
      params={"low": crouch_low, "high": TRUNK_HEIGHT + 0.01, "std": 0.025})
  cfg.rewards["flat_feet"] = RewardTermCfg(
    func=crawl_rewards.flat_feet, weight=0.3,
    params={"sensor_name": feet, "std": 0.2,
            "asset_cfg": SceneEntityCfg("robot", body_names=("left_foot", "right_foot"))})
  # From the lean runs: no skating, no twisting, no foot left down for long.
  cfg.rewards["foot_slip"].weight = -2.0
  cfg.rewards["yaw_rate_error"] = RewardTermCfg(
    func=crawl_rewards.yaw_rate_error, weight=-1.0, params=cmd)
  cfg.rewards["stance_too_long"] = RewardTermCfg(
    func=crawl_rewards.stance_too_long, weight=-2.0,
    params={"sensor_name": feet, "max_time": 1.0, "max_over": 2.0, **cmd})

  # -- slow clock and no flicks, as the slow lean task (r20)
  freq = {"freq": gait_freq}  # r67: 1.2 Hz (r64 topped out at 0.37 m/s on 0.8 Hz)
  for group in ("actor", "critic"):
    cfg.observations[group].terms["gait_clock"].params = dict(freq)
  cfg.rewards["gait_contact"].params.update(freq)
  cfg.rewards["step_cycle"].params.update(freq)
  cfg.rewards["stance_too_long"].params["max_time"] = 1.6
  # Tracking sized to these slow commands (see lean_env_cfg, r20 stood still).
  cfg.rewards["track_linear_velocity"].params["std"] = 0.03
  cfg.rewards["track_angular_velocity"].params["std"] = 0.15
  cfg.rewards["progress"].weight = 3.0
  # r23: no bouncing. Feet that land after < 0.15 s in the air, and trunk
  # vertical speed (x2), cost more (r22 popped its main feet up for 20-30 ms).
  cfg.rewards["micro_hop"] = RewardTermCfg(
    func=crawl_rewards.micro_hop, weight=-2.0, params={"sensor_name": feet, "min_air": 0.15})
  cfg.rewards["base_vertical_vel"].weight = -10.0
  cfg.rewards["joint_speed_excess"] = RewardTermCfg(
    func=crawl_rewards.joint_speed_excess, weight=-0.1, params={"limit": speed_limit})  # rad/s; r67: 6 (3 = 25 % of the servo)

  if avg_track:
    tr = cfg.rewards["track_linear_velocity"]
    cfg.rewards["track_linear_velocity"] = RewardTermCfg(
      func=crawl_rewards.track_lin_xy_avg, weight=tr.weight, params={**tr.params, "tau": avg_track})
  if flight:
    cfg.rewards["feet_airborne"].weight = 0.0
    cfg.rewards["micro_hop"].weight = 0.0
    cfg.rewards["base_vertical_vel"].weight = -2.0
  if hip_yaw_std:
    hips_rest = r"(rear_hip_yaw|.*_hip_roll|.*_foot_roll)"
    main_yaw = r"(left|right)_hip_yaw"
    legs = r".*_(hip_pitch|knee|ankle_pitch)"
    pose = cfg.rewards["pose"].params
    pose["std_standing"] = {hips_rest: 0.1, main_yaw: 0.1, legs: 0.15}
    for k in ("std_walking", "std_running"):
      pose[k] = {hips_rest: 0.5, main_yaw: hip_yaw_std, legs: 0.8}

  if dash:
    twist.ranges.lin_vel_x, twist.ranges.lin_vel_y, twist.ranges.ang_vel_z = (1.0, 1.0), (0.0, 0.0), (0.0, 0.0)
    twist.rel_standing_envs = 0.0
    twist.heading_command = False  # straight ahead only, no random heading targets
    twist.ranges.heading = None
    if not play:
      cfg.curriculum["command_vel"].params["velocity_stages"] = [
        {"step": 0, "lin_vel_x": (1.0, 1.0), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (0.0, 0.0)}]
    for k in ("track_linear_velocity", "progress", "gait_contact", "step_cycle", "feet_airborne",
              "micro_hop"):
      cfg.rewards[k].weight = 0.0
    cfg.rewards["forward_speed"] = RewardTermCfg(
      func=crawl_rewards.forward_speed, weight=6.0, params={"cap": 1.5})
    cfg.rewards["lateral_speed"] = RewardTermCfg(func=crawl_rewards.lateral_speed_sq, weight=-4.0)
    cfg.rewards["base_vertical_vel"].weight = -2.0
    cfg.rewards["joint_speed_excess"].params["limit"] = 11.9
    cfg.rewards["upright"] = RewardTermCfg(
      func=crawl_rewards.upright_pitch_band, weight=cfg.rewards["upright"].weight,
      params={"forward_deg": 25.0, "limit_deg": 10.0})
    cfg.rewards["base_height"] = RewardTermCfg(
      func=crawl_rewards.base_height_band, weight=1.0,
      params={"low": 0.13, "high": TRUNK_HEIGHT + 0.01, "std": 0.025})
    cfg.rewards["pose"].weight *= 0.5

  if knee_tau:  # r95: knee torque above the continuous rating costs
    cfg.rewards["knee_torque"] = RewardTermCfg(
      func=crawl_rewards.knee_torque_excess, weight=-1.0, params={"limit": knee_tau})

  # -- terminations: back on three legs, or tipped
  cfg.terminations["too_low"] = TerminationTermCfg(
    func=envs_mdp.root_height_below_minimum, params={"minimum_height": MIN_HEIGHT})
  cfg.terminations["fell_over"].params["limit_angle"] = math.radians(45.0)
  return cfg
