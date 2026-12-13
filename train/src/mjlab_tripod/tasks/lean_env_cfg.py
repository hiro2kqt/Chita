"""Tripod lean task: crawl in any direction while holding a commanded trunk tilt.

Question it answers: how does the tripod walk when its body is leaned, in any
direction, up to 30 deg? The static reach is far larger (63-89 deg in every
direction with all three feet down, see docs/training_log.md), so the limit
here is walking, not posture.

Built on the crawl task (v6 rewards: gait clock with any leg order, smooth
body). Changes:
  - a "lean" command (projected-gravity target, lean.py), observed by actor
    and critic, max tilt ramping 5 -> 30 deg from iteration 300 to 1500;
  - lean tracking replaces the upright term; the pose reward is loose
    (lean_v2; lean_v1 had it off and stood lopsided);
  - velocity commands in every direction: wider sideways range, no
    forward-only envs;
  - lean_v3: every foot must step (stance_too_long), foot slip costs 20x more,
    yaw-rate error is penalized. lean_v2 skated its left foot (99% contact,
    sliding 0.13 m/s) and twisted +-9 deg per step; with no slip, 0.12 m/s at
    1.25 Hz needs ~96 mm strides, i.e. legs reaching forward;
  - r14: a step counts only if the foot rose at least 1 cm, every foot
    must make one such step per gait cycle (step_cycle), and the legs stay near
    the SPIDER pose while the lean command is near level (level_pose); a small
    bonus for main feet flat on the ground (flat_feet).
lean_v1/v2/v4 trained from scratch (the observation changed); lean_v3 fine-tunes
lean_v2 (finetune=True: full lean and command ranges from step 0, since the
curriculum counter restarts on resume).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp

from mjlab_tripod.tasks import lean
from mjlab_tripod.tasks import rewards as crawl_rewards
from mjlab_tripod.tasks.actions import filtered
from mjlab_tripod.robot import SOLE_SITES
from mjlab_tripod.tasks.crawl_env_cfg import LIN_X, YAW, tripod_crawl_flat_env_cfg

STEPS_PER_ITER = 24  # rl_cfg num_steps_per_env
ACTION_ALPHA = 0.5  # joint target low-pass, cutoff ~5.5 Hz at 50 Hz (r17: 0.3)

LIN_Y = (-0.06, 0.06)
LIN_X_LATE = (-0.15, 0.20)
LIN_Y_LATE = (-0.10, 0.10)
YAW_LATE = (-0.8, 0.8)

# Slow variant (r20, task Mjlab-Lean-Slow-Flat-Tripod): a 0.8 Hz gait clock
# (each leg ~0.31 s to swing, was 0.2 s), commands scaled to stride ~ reach.
SLOW_GAIT_FREQ = 0.8
SLOW_LIN_X, SLOW_LIN_Y, SLOW_YAW = (-0.05, 0.06), (-0.03, 0.03), (-0.3, 0.3)
SLOW_LIN_X_LATE, SLOW_LIN_Y_LATE, SLOW_YAW_LATE = (-0.06, 0.08), (-0.05, 0.05), (-0.5, 0.5)

MAX_TILT_DEG = 30.0
LEAN_RAMP_ITERS = (300, 1500)


def tripod_lean_flat_env_cfg(play: bool = False, finetune: bool = False,
                             slow: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = tripod_crawl_flat_env_cfg(play=play)
  lin_x, lin_y, yaw = (SLOW_LIN_X, SLOW_LIN_Y, SLOW_YAW) if slow else (LIN_X, LIN_Y, YAW)
  lin_x_late, lin_y_late, yaw_late = ((SLOW_LIN_X_LATE, SLOW_LIN_Y_LATE, SLOW_YAW_LATE) if slow
                                      else (LIN_X_LATE, LIN_Y_LATE, YAW_LATE))

  # -- commands
  cfg.commands["lean"] = lean.LeanCommandCfg(
    resampling_time_range=(3.0, 6.0),
    max_tilt_deg=MAX_TILT_DEG,
    start_tilt_deg=MAX_TILT_DEG if play or finetune else 5.0,
    ramp_steps=(0, 1) if play or finetune else tuple(i * STEPS_PER_ITER for i in LEAN_RAMP_ITERS),
  )
  twist = cfg.commands["twist"]
  twist.rel_forward_envs = 0.0
  twist.ranges.lin_vel_x = lin_x
  twist.ranges.ang_vel_z = yaw
  twist.ranges.lin_vel_y = lin_y_late if play or finetune else lin_y
  if finetune:
    cfg.curriculum.pop("command_vel", None)
  if not play and not finetune:
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {"step": 0, "lin_vel_x": lin_x, "lin_vel_y": lin_y, "ang_vel_z": yaw},
      {"step": 1500 * STEPS_PER_ITER, "lin_vel_x": lin_x_late, "lin_vel_y": lin_y_late,
       "ang_vel_z": yaw_late},
    ]
  if play or finetune:
    twist.ranges.lin_vel_x = lin_x_late
    twist.ranges.ang_vel_z = yaw_late

  # -- actions: low-pass filtered joint targets (actions.py; r14 tapped its feet at 7 Hz)
  cfg.actions["joint_pos"] = filtered(cfg.actions["joint_pos"], alpha=ACTION_ALPHA)

  # -- observations: the lean target
  for group in ("actor", "critic"):
    cfg.observations[group].terms["lean_command"] = ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "lean"})

  # -- rewards: track the lean (coarse + fine), no level-body term
  cfg.rewards.pop("upright", None)
  # lean_v1 had pose off: it settled on a lopsided stance (one main leg straight
  # under the body like a post, the other folded out). A loose pull back toward
  # the SPIDER stance; a 15 deg lean needs only 0.1-0.5 rad joint changes.
  cfg.rewards["pose"].weight = 0.2
  hips = r".*_(hip_yaw|hip_roll|foot_roll)"  # foot_roll: the 5-servo tail (t_foot_ankle models)
  legs = r".*_(hip_pitch|knee|ankle_pitch)"
  for mode in ("std_standing", "std_walking", "std_running"):
    cfg.rewards["pose"].params[mode] = {hips: 0.5, legs: 0.6 if mode == "std_standing" else 0.8}
  cfg.rewards["track_lean"] = RewardTermCfg(
    func=lean.track_lean, weight=1.0, params={"std": 0.25, "command_name": "lean"})
  cfg.rewards["track_lean_fine"] = RewardTermCfg(
    func=lean.track_lean, weight=1.5, params={"std": 0.08, "command_name": "lean"})

  # -- lean_v3: step with every foot, no skating, no side-to-side twist
  feet_sensor = cfg.rewards["foot_slip"].params["sensor_name"]
  cfg.rewards["stance_too_long"] = RewardTermCfg(
    func=crawl_rewards.stance_too_long, weight=-4.0,
    params={"sensor_name": feet_sensor, "command_name": "twist", "max_time": 1.0, "max_over": 2.0})
  # lean_v3 first try (-1, 1.2 s, cap 1 s): at 400 iterations the left foot still
  # stayed down 6 s at a time walking forward; the cost summed to ~0.01 per episode.
  cfg.rewards["foot_slip"].weight = -2.0  # was -0.1: 0.13 m/s of sliding cost ~nothing
  cfg.rewards["yaw_rate_error"] = RewardTermCfg(
    func=crawl_rewards.yaw_rate_error, weight=-1.0, params={"command_name": "twist"})

  # -- r14: a step counts only if the foot rose >= 1 cm; every foot steps
  # once per gait cycle; legs near the SPIDER pose while the body is level.
  cfg.rewards["step_cycle"] = RewardTermCfg(
    func=crawl_rewards.step_cycle, weight=2.0,
    params={"sensor_name": feet_sensor, "height_sensor_name": "foot_height_scan",
            "command_name": "twist", "min_height": 0.010})
  cfg.rewards["level_pose"] = RewardTermCfg(
    func=crawl_rewards.level_pose, weight=1.0, params={"std": 0.35, "command_name": "lean"})
  # Main feet flat on the ground (a small bonus; the rear foot is a sphere).
  cfg.rewards["flat_feet"] = RewardTermCfg(
    func=crawl_rewards.flat_feet, weight=0.3,
    params={"sensor_name": feet_sensor, "std": 0.2,
            "asset_cfg": SceneEntityCfg("robot", body_names=("left_foot", "right_foot"))})

  if slow:
    # -- r20: slow clock, no flicks, balance by shifting the hips
    freq = {"freq": SLOW_GAIT_FREQ}
    for group in ("actor", "critic"):
      cfg.observations[group].terms["gait_clock"].params = dict(freq)
    cfg.rewards["gait_contact"].params.update(freq)
    cfg.rewards["step_cycle"].params.update(freq)
    # each foot stands ~0.94 s per 1.25 s cycle
    cfg.rewards["stance_too_long"].params["max_time"] = 1.6
    # Tracking sized to the halved commands: with std 0.075, standing still at a
    # 0.06 m/s command still scored exp(-0.64) = 53% (r20 stood by 600).
    cfg.rewards["track_linear_velocity"].params["std"] = 0.03
    cfg.rewards["track_angular_velocity"].params["std"] = 0.15
    cfg.rewards["progress"].weight = 3.0
    # Balance by shifting the hips, paid per real step (balanced_step; r21/r23
    # farmed the per-step com_over_support by hovering the rear foot).
    cfg.rewards["balanced_step"] = RewardTermCfg(
      func=crawl_rewards.balanced_step, weight=3.0,
      params={"sensor_name": feet_sensor, "height_sensor_name": "foot_height_scan",
              "command_name": "twist", "std": 0.015,
              "asset_cfg": SceneEntityCfg("robot", site_names=SOLE_SITES, preserve_order=True)})
    # r23: no bouncing. Feet that land after < 0.15 s in the air, and trunk
    # vertical speed (x2), cost more (r22 popped its main feet up for 20-30 ms).
    cfg.rewards["micro_hop"] = RewardTermCfg(
      func=crawl_rewards.micro_hop, weight=-2.0, params={"sensor_name": feet_sensor, "min_air": 0.15})
    cfg.rewards["base_vertical_vel"].weight = -10.0
    cfg.rewards["joint_speed_excess"] = RewardTermCfg(
      func=crawl_rewards.joint_speed_excess, weight=-0.1, params={"limit": 3.0})
  return cfg
