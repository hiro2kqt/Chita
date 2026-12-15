"""Crawl-specific reward terms.

mjlab's tracking terms fold body bounce (z velocity) and roll/pitch rates into
the tracking error, and its air-time term pays every step a foot is airborne.
For a small crawler stepping with large body motion this made tracking reward
vanish while stepping in place paid well (run vast_v2, 2026-12-10). These terms
separate the parts and pay for progress toward the command directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


def track_lin_xy(env: ManagerBasedRlEnv, std: float, command_name: str,
                 asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """exp(-|v_xy - cmd_xy|^2 / std^2), body frame, without the z-velocity term."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  err = torch.sum(torch.square(cmd[:, :2] - asset.data.root_link_lin_vel_b[:, :2]), dim=1)
  return torch.exp(-err / std**2)


class track_lin_xy_avg:
  """exp(-|v_avg - cmd_xy|^2 / std^2) on the body-frame xy velocity averaged over about tau s.

  r82: the instantaneous tracking (track_lin_xy, std 0.03 m/s) charges every in-step sway and
  push-off surge, which favours tiny shuffling steps. Averaged over a step or two, the body may sway
  sideways and surge forward within each step, and still has to hold the commanded speed.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    self.avg = torch.zeros(env.num_envs, 2, device=env.device)
    self.a = env.step_dt / cfg.params.get("tau", 0.5)

  def reset(self, env_ids=None):
    if env_ids is None:
      self.avg.zero_()
    else:
      self.avg[env_ids] = 0.0

  def __call__(self, env: ManagerBasedRlEnv, std: float, command_name: str, tau: float = 0.5,
               asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    self.avg += self.a * (asset.data.root_link_lin_vel_b[:, :2] - self.avg)
    err = torch.sum(torch.square(cmd[:, :2] - self.avg), dim=1)
    return torch.exp(-err / std**2)


def track_yaw(env: ManagerBasedRlEnv, std: float, command_name: str,
              asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """exp(-(w_z - cmd_wz)^2 / std^2), without the roll/pitch-rate term."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  err = torch.square(cmd[:, 2] - asset.data.root_link_ang_vel_b[:, 2])
  return torch.exp(-err / std**2)


def progress(env: ManagerBasedRlEnv, command_name: str, min_command: float = 0.03,
             asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Velocity along the commanded direction as a fraction of the command, in [-1, 1].

  Linear in speed, so moving a little in the right direction already pays
  (the exp tracking terms are flat far from the target). Zero below min_command.
  """
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)[:, :2]
  speed = torch.norm(cmd, dim=1)
  along = torch.sum(asset.data.root_link_lin_vel_b[:, :2] * cmd, dim=1) / speed.clamp(min=1e-6)
  frac = (along / speed.clamp(min=1e-6)).clamp(-1.0, 1.0)
  return frac * (speed > min_command).float()


def landing_air_time(env: ManagerBasedRlEnv, sensor_name: str, command_name: str,
                     threshold: float = 0.1, max_time: float = 0.4,
                     command_threshold: float = 0.03) -> torch.Tensor:
  """Paid once per touchdown: (swing time - threshold), swing capped at max_time.

  Short shuffles (< threshold) cost; no pay while a foot just hangs in the air.
  Only when a command is given.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  first = sensor.compute_first_contact(env.step_dt).float()
  swing = sensor.data.last_air_time.clamp(max=max_time)
  reward = torch.sum((swing - threshold) * first, dim=1)
  cmd = env.command_manager.get_command(command_name)
  moving = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])) > command_threshold
  return reward * moving.float()


# -- gait clock (v4) ---------------------------------------------------------
# One global clock; each leg swings in its own third of the cycle, one leg at a
# time (a crawl). Leg order follows the foot contact sensor: left, right, rear.
GAIT_FREQ = 1.25          # Hz: one full left -> rear -> right cycle per 0.8 s
SWING_FRAC = 0.25         # each leg airborne for 25% of the cycle (0.2 s)
LEG_OFFSETS = (0.0, 2.0 / 3.0, 1.0 / 3.0)  # left, right, rear: left, rear, right


def _phase(env: ManagerBasedRlEnv, freq=GAIT_FREQ) -> torch.Tensor:
  """Gait phase in [0, 1). freq: a fixed Hz, or a tuple (f_slow, f_fast, v_fast) for a cadence
  that follows the command (r95): f = f_slow at a zero command rising linearly to f_fast at
  |v_xy| + 0.1 |w_z| >= v_fast; the phase is integrated once per env step so it never jumps."""
  if not isinstance(freq, (tuple, list)):
    t = env.episode_length_buf.float() * env.step_dt
    return torch.remainder(t * freq, 1.0)
  f_slow, f_fast, v_fast = freq
  if getattr(env, "_vphase_step", None) != env.common_step_counter or not hasattr(env, "_vphase"):
    cmd = env.command_manager.get_command("twist")
    sp = cmd[:, :2].norm(dim=1) + 0.1 * cmd[:, 2].abs()
    f = f_slow + (f_fast - f_slow) * (sp / v_fast).clamp(0.0, 1.0)
    prev = getattr(env, "_vphase", None)
    if prev is None or prev.shape[0] != env.num_envs:
      prev = torch.zeros(env.num_envs, device=env.device)
    ph = torch.remainder(prev + f * env.step_dt, 1.0)
    env._vphase = torch.where(env.episode_length_buf <= 1, torch.zeros_like(ph), ph)
    env._vphase_step = env.common_step_counter
  return env._vphase


def gait_clock(env: ManagerBasedRlEnv, freq=GAIT_FREQ) -> torch.Tensor:
  """Observation: [sin, cos] of the gait phase."""
  p = 2.0 * torch.pi * _phase(env, freq)
  return torch.stack((torch.sin(p), torch.cos(p)), dim=1)


def _moving(env: ManagerBasedRlEnv, command_name: str, threshold: float) -> torch.Tensor:
  cmd = env.command_manager.get_command(command_name)
  return (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])) > threshold


def gait_contact(env: ManagerBasedRlEnv, sensor_name: str, command_name: str,
                 command_threshold: float = 0.03) -> torch.Tensor:
  """Fraction of feet whose contact matches the clock, in [0, 1].

  Moving: a leg should be up in its swing window and down otherwise.
  Standing command: all feet down.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  contact = sensor.data.found > 0                                   # [B, 3]
  offsets = torch.tensor(LEG_OFFSETS, device=env.device)
  leg_phase = torch.remainder(_phase(env)[:, None] - offsets, 1.0)  # [B, 3]
  swing = leg_phase < SWING_FRAC
  swing = swing & _moving(env, command_name, command_threshold)[:, None]
  return (contact != swing).float().mean(dim=1)


# -- no jumping (v4) ---------------------------------------------------------
def feet_airborne(env: ManagerBasedRlEnv, sensor_name: str, min_air: int = 2) -> torch.Tensor:
  """1 when at least min_air feet are off the ground (2 of 3 = hop risk, 3 = flight)."""
  sensor: ContactSensor = env.scene[sensor_name]
  return ((sensor.data.found == 0).sum(dim=1) >= min_air).float()


def base_vertical_vel(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Squared vertical velocity of the base (bounce)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(asset.data.root_link_lin_vel_b[:, 2])


# -- turning (v5) ------------------------------------------------------------
def yaw_progress(env: ManagerBasedRlEnv, command_name: str, min_command: float = 0.1,
                 asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Yaw rate as a fraction of the commanded yaw rate, in [-1, 1].

  The turning counterpart of progress(): linear, so starting to turn pays
  even when the exp tracking term is still flat. Zero below min_command.
  """
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)[:, 2]
  wz = asset.data.root_link_ang_vel_b[:, 2]
  safe = torch.where(cmd.abs() > 1e-6, cmd, torch.ones_like(cmd))
  frac = (wz / safe).clamp(-1.0, 1.0)
  return frac * (cmd.abs() > min_command).float()


# -- freer posture, smooth body (v6) -----------------------------------------
def swing_slots(env: ManagerBasedRlEnv, sensor_name: str, command_name: str,
                command_threshold: float = 0.03, freq: float = GAIT_FREQ) -> torch.Tensor:
  """Rhythm without a fixed leg order, in {0, 1}.

  The clock has three swing windows per cycle (same timing as gait_contact).
  Moving: inside a window exactly one foot (any foot) should be up, outside
  all feet down. Standing command: all feet down. The policy picks the order.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  n_air = (sensor.data.found == 0).sum(dim=1)
  slot_phase = torch.remainder(_phase(env, freq) * len(LEG_OFFSETS), 1.0)  # [B], 3 slots per cycle
  in_window = slot_phase < SWING_FRAC * len(LEG_OFFSETS)
  moving = _moving(env, command_name, command_threshold)
  want = (in_window & moving).long()
  return (n_air == want).float()


def upright_deadband(env: ManagerBasedRlEnv, limit_deg: float = 17.0, std: float = 0.15,
                     asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """1 while the trunk tilts less than limit_deg, falling off beyond it.

  Lets the policy lean (e.g. forward, or into a turn) without cost.
  """
  asset: Entity = env.scene[asset_cfg.name]
  g = asset.data.projected_gravity_b
  sin_tilt = torch.norm(g[:, :2], dim=1)
  excess = (sin_tilt - torch.sin(torch.deg2rad(torch.tensor(limit_deg)))).clamp(min=0.0)
  return torch.exp(-torch.square(excess) / std**2)


class body_ang_acc:
  """Squared roll/pitch angular acceleration of the trunk (rad/s^2)^2: jerky tilting."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    self.prev = torch.zeros((env.num_envs, 2), device=env.device)
    self.dt = env.step_dt

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.prev[env_ids if env_ids is not None else slice(None)] = 0.0

  def __call__(self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    w = asset.data.root_link_ang_vel_b[:, :2]
    fresh = env.episode_length_buf <= 1  # no previous sample right after a reset
    acc = torch.where(fresh[:, None], torch.zeros_like(w), (w - self.prev) / self.dt)
    self.prev = w.clone()
    return torch.sum(torch.square(acc), dim=1)


# -- every leg steps, no skating (lean_v3) -----------------------------------
def stance_too_long(env: ManagerBasedRlEnv, sensor_name: str, command_name: str,
                    max_time: float = 1.2, max_over: float = 1.0,
                    command_threshold: float = 0.03) -> torch.Tensor:
  """Sum over feet of the time (s, capped at max_over) a foot has stayed down past max_time.

  swing_slots only asks for "one foot up" in each window, so lean_v2 always
  lifted the right or rear foot and skated the left one (99% contact, sliding
  ~0.13 m/s). Moving commands only.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  t = sensor.data.current_contact_time                               # [B, 3]
  over = (t - max_time).clamp(min=0.0, max=max_over).sum(dim=1)
  return over * _moving(env, command_name, command_threshold).float()


def yaw_rate_error(env: ManagerBasedRlEnv, command_name: str,
                   asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Squared yaw-rate error (rad/s)^2: the body twisting side to side each step."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)[:, 2]
  return torch.square(asset.data.root_link_ang_vel_b[:, 2] - cmd)


# -- real steps: every foot, at least 1 cm up, once per gait cycle (r14) --
class step_cycle:
  """Counts real steps against the gait clock.

  A landing is a valid step when the foot's peak height since lift-off reached
  min_height (contact alone counts a 1 mm shuffle as a step). Per foot and
  gait cycle (moving commands only):
    +1 for the first valid step of that foot in the cycle,
    -extra_cost for each further landing of that foot in the cycle (r14 at
       600 iterations tapped every foot ~7 times a second, 6 mm strides),
    -scuff_cost for each landing below min_height (a scuff),
    -2 at the end of the cycle for each foot without a valid step.
  Costs 1 (r17, with the action filter) made every attempt to step cost more
  than standing: it stood still on all feet by 500 iterations. 0.5 since r19.
  The order of the feet is free. Logs the share of feet with a valid step per
  cycle (Metrics/step_cycle_valid) and the peak of scuffs.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    sensor: ContactSensor = env.scene[cfg.params["sensor_name"]]
    feet = cfg.params.get("feet")
    n_feet = sensor.data.found.shape[1] if feet is None else len(feet)
    self.peak = torch.zeros(env.num_envs, n_feet, device=env.device)
    self.done = torch.zeros(env.num_envs, n_feet, dtype=torch.bool, device=env.device)
    self.prev_phase = torch.zeros(env.num_envs, device=env.device)
    self.step_dt = env.step_dt

  def reset(self, env_ids=None):
    if env_ids is None:
      env_ids = slice(None)
    self.peak[env_ids] = 0.0
    self.done[env_ids] = False
    self.prev_phase[env_ids] = 0.0

  def __call__(self, env: ManagerBasedRlEnv, sensor_name: str, height_sensor_name: str,
               command_name: str, min_height: float = 0.010,
               command_threshold: float = 0.03, feet: tuple[int, ...] | None = None,
               scuff_cost: float = 0.5, extra_cost: float = 0.5,
               freq: float = GAIT_FREQ) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    heights = env.scene[height_sensor_name].data.heights                # [B, F]
    in_air = sensor.data.found == 0
    if feet is not None:  # only these feet count (biped: the two main feet)
      heights, in_air = heights[:, list(feet)], in_air[:, list(feet)]
    self.peak = torch.where(in_air, torch.maximum(self.peak, heights), self.peak)
    landed = sensor.compute_first_contact(dt=self.step_dt)              # [B, F]
    if feet is not None:
      landed = landed[:, list(feet)]
    valid = landed & (self.peak >= min_height)
    scuff = landed & (self.peak < min_height)
    first_valid = valid & ~self.done
    extra = valid & self.done  # a second (third, ...) step of the same foot this cycle
    self.done |= valid
    self.peak = torch.where(landed, torch.zeros_like(self.peak), self.peak)

    phase = _phase(env, freq)
    wrapped = phase < self.prev_phase                                   # new cycle
    self.prev_phase = phase
    moving = _moving(env, command_name, command_threshold)
    missing = (~self.done & wrapped[:, None]).float().sum(dim=1)
    if wrapped.any():
      m = wrapped & moving
      if m.any():
        env.extras["log"]["Metrics/step_cycle_valid"] = self.done[m].float().mean()
    self.done = torch.where(wrapped[:, None], torch.zeros_like(self.done), self.done)

    r = (first_valid.float().sum(dim=1) - scuff_cost * scuff.float().sum(dim=1)
         - extra_cost * extra.float().sum(dim=1) - 2.0 * missing)
    return r * moving.float()


def level_pose(env: ManagerBasedRlEnv, std: float, command_name: str = "lean",
               fade_deg: float = 15.0, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Stay near the default (SPIDER) joint pose while the lean command is small.

  exp(-mean((q - q0)^2) / std^2), weighted 1 at a level command down to 0 at
  fade_deg of commanded tilt, so a leaned body may reshape the legs freely.
  lean_v2/v3 walked level with one main leg spread wide and the other tucked.
  """
  asset: Entity = env.scene[asset_cfg.name]
  err = torch.mean(torch.square(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
  tilt = torch.norm(env.command_manager.get_command(command_name), dim=1)  # sin(tilt)
  w = (1.0 - tilt / torch.sin(torch.deg2rad(torch.tensor(fade_deg)))).clamp(0.0, 1.0)
  return w * torch.exp(-err / std**2)


def flat_feet(env: ManagerBasedRlEnv, sensor_name: str, asset_cfg: SceneEntityCfg,
              std: float = 0.2) -> torch.Tensor:
  """Main feet (flat plates) level while on the ground, in [0, 2].

  Per foot on the ground: exp(-angle^2 / std^2), angle between the foot's z
  axis and the world vertical (small-angle form 2 (1 - cos)). The rear foot is
  a sphere and is left out. asset_cfg: the two foot bodies (left, right), which
  are the first two columns of the contact sensor.
  """
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.body_link_quat_w[:, asset_cfg.body_ids]               # [B, 2, 4] wxyz
  w, x, y = q[..., 0], q[..., 1], q[..., 2]
  cos_tilt = 1.0 - 2.0 * (x * x + y * y)                               # z of the foot's z axis
  ang2 = 2.0 * (1.0 - cos_tilt)
  sensor: ContactSensor = env.scene[sensor_name]
  down = (sensor.data.found[:, :2] > 0).float()
  return torch.sum(down * torch.exp(-ang2 / std**2), dim=1)



# -- two legs and a tail (biped task, r15) ------------------------------------
BIPED_SWING = 0.35  # each main foot swings 35% of the cycle; double support between


def biped_gait(env: ManagerBasedRlEnv, sensor_name: str, command_name: str,
               command_threshold: float = 0.03, freq: float = GAIT_FREQ) -> torch.Tensor:
  """Main feet (sensor columns 0, 1) match an alternating clock, in [0, 1].

  Same clock as gait_clock: left swings in phase [0, 0.35), right in
  [0.5, 0.85), both down otherwise. Standing command: both down.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  contact = sensor.data.found[:, :2] > 0
  phase = _phase(env, freq)
  swing = torch.stack((phase < BIPED_SWING, (phase >= 0.5) & (phase < 0.5 + BIPED_SWING)), dim=1)
  swing = swing & _moving(env, command_name, command_threshold)[:, None]
  return (contact != swing).float().mean(dim=1)


def main_feet_airborne(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """1 when both main feet are off the ground (a hop)."""
  sensor: ContactSensor = env.scene[sensor_name]
  return (sensor.data.found[:, :2] == 0).all(dim=1).float()


def tail_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """1 while the tail (rear foot, sensor column 2) touches the ground."""
  sensor: ContactSensor = env.scene[sensor_name]
  return (sensor.data.found[:, 2] > 0).float()


def base_height(env: ManagerBasedRlEnv, target: float, std: float,
                asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """exp(-(z - target)^2 / std^2) of the trunk height (flat ground)."""
  asset: Entity = env.scene[asset_cfg.name]
  z = asset.data.root_link_pos_w[:, 2]
  return torch.exp(-torch.square(z - target) / std**2)



def base_height_band(env: ManagerBasedRlEnv, low: float, high: float, std: float,
                     asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """1 while the trunk height is within [low, high], falling off outside (r74: free to crouch)."""
  asset: Entity = env.scene[asset_cfg.name]
  z = asset.data.root_link_pos_w[:, 2]
  excess = (low - z).clamp(min=0.0) + (z - high).clamp(min=0.0)
  return torch.exp(-torch.square(excess) / std**2)


def upright_pitch_band(env: ManagerBasedRlEnv, forward_deg: float, limit_deg: float = 10.0,
                       std: float = 0.15, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """As upright_deadband, but a nose-down pitch is free up to forward_deg (r72: lean into the run).

  Roll and nose-up pitch stay free only up to limit_deg. Nose-down gives gravity a +x component in
  the trunk frame.
  """
  asset: Entity = env.scene[asset_cfg.name]
  g = asset.data.projected_gravity_b
  s_fwd = torch.sin(torch.deg2rad(torch.tensor(forward_deg)))
  s_lim = torch.sin(torch.deg2rad(torch.tensor(limit_deg)))
  pitch_excess = torch.where(g[:, 0] > 0, (g[:, 0] - s_fwd).clamp(min=0.0), (-g[:, 0] - s_lim).clamp(min=0.0))
  roll_excess = (g[:, 1].abs() - s_lim).clamp(min=0.0)
  return torch.exp(-(torch.square(pitch_excess) + torch.square(roll_excess)) / std**2)


# -- slow, balanced crawl: shift the hips over the stance feet (r20) ----------
def com_over_support(env: ManagerBasedRlEnv, sensor_name: str, command_name: str,
                     std: float = 0.015, command_threshold: float = 0.03, max_air: float = 0.5,
                     asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """While exactly one foot is up: exp(-d^2 / std^2), d = horizontal distance
  of the whole-body CoM from the segment joining the two feet on the ground.

  With one foot up the tripod stands on a line (two plates, or a plate and the
  rear tip), so balance means the hips moved over that line before the lift.
  0 when no foot or two feet are up; moving commands only. r19 instead flicked
  one foot up and down in under 0.2 s and kept the trunk still.
  """
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  down = sensor.data.found > 0                                          # [B, 3]
  # only during a step: the lifted foot has been up less than max_air (r21 held
  # the rear foot up for good and stood on the two plates to collect this term)
  in_step = ((~down) & (sensor.data.current_air_time < max_air)).any(dim=1)
  one_up = (down.sum(dim=1) == 2) & in_step
  feet = asset.data.site_pos_w[:, asset_cfg.site_ids, :2]               # [B, 3, 2]
  # the two feet on the ground, in order
  idx = torch.argsort((~down).float(), dim=1, stable=True)[:, :2]        # down first
  a = torch.gather(feet, 1, idx[:, :1, None].expand(-1, 1, 2)).squeeze(1)
  b = torch.gather(feet, 1, idx[:, 1:2, None].expand(-1, 1, 2)).squeeze(1)
  com = asset.data.data.subtree_com[:, asset.indexing.root_body_id, :2]
  ab = b - a
  t = (torch.sum((com - a) * ab, dim=1) / torch.sum(ab * ab, dim=1).clamp(min=1e-6)).clamp(0.0, 1.0)
  d = torch.norm(com - (a + t[:, None] * ab), dim=1)
  r = torch.exp(-torch.square(d) / std**2)
  return r * one_up.float() * _moving(env, command_name, command_threshold).float()


def joint_speed_excess(env: ManagerBasedRlEnv, limit: float = 3.0,
                       asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Sum over joints of (|qdot| - limit)^2 above limit (rad/s): no flicks.

  HD-1910 tops out near 6.5 rad/s; 3 rad/s is a deliberate step.
  """
  asset: Entity = env.scene[asset_cfg.name]
  excess = (asset.data.joint_vel.abs() - limit).clamp(min=0.0)
  return torch.sum(torch.square(excess), dim=1)


def micro_hop(env: ManagerBasedRlEnv, sensor_name: str, min_air: float = 0.15) -> torch.Tensor:
  """Count of feet landing after less than min_air (s) in the air.

  r22 popped its main feet off the ground for 20-30 ms at a time (every lift
  under 0.1 s): a bounce, not a step. A real step at the 0.8 Hz clock takes ~0.3 s.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  landed = sensor.compute_first_contact(dt=env.step_dt)
  short = sensor.data.last_air_time < min_air
  return (landed & short).float().sum(dim=1)


class balanced_step:
  """Pays, at each real step's landing, how well the hips sat over the stance feet.

  While a foot is up and the other two are down, accumulate
  exp(-d^2 / std^2), d = horizontal distance of the whole-body CoM from the
  segment joining the two stance feet (0 while two feet are up). At landing,
  if the step was real (peak >= min_height, air time >= min_air), pay the mean
  of that score over the swing; otherwise nothing. Replaces com_over_support,
  which r21 and r23 farmed by hovering the rear foot (r23 also tapped it down
  briefly so the air-time cap kept resetting).
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    n = env.scene[cfg.params["sensor_name"]].data.found.shape[1]
    self.score = torch.zeros(env.num_envs, n, device=env.device)
    self.count = torch.zeros(env.num_envs, n, device=env.device)
    self.peak = torch.zeros(env.num_envs, n, device=env.device)
    others = [[j for j in range(n) if j != i] for i in range(n)]
    self.others = torch.tensor(others, device=env.device)                # [3, 2]

  def reset(self, env_ids=None):
    if env_ids is None:
      env_ids = slice(None)
    self.score[env_ids] = 0.0
    self.count[env_ids] = 0.0
    self.peak[env_ids] = 0.0

  def __call__(self, env: ManagerBasedRlEnv, sensor_name: str, height_sensor_name: str,
               command_name: str, std: float = 0.015, min_height: float = 0.010,
               min_air: float = 0.15, command_threshold: float = 0.03,
               asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    down = sensor.data.found > 0                                         # [B, 3]
    up = ~down
    heights = env.scene[height_sensor_name].data.heights
    self.peak = torch.where(up, torch.maximum(self.peak, heights), self.peak)

    feet = asset.data.site_pos_w[:, asset_cfg.site_ids, :2]              # [B, 3, 2]
    com = asset.data.data.subtree_com[:, asset.indexing.root_body_id, :2]  # [B, 2]
    a = feet[:, self.others[:, 0]]                                       # [B, 3, 2] per lifted foot
    b = feet[:, self.others[:, 1]]
    ab = b - a
    t = (torch.sum((com[:, None] - a) * ab, dim=-1) / torch.sum(ab * ab, dim=-1).clamp(min=1e-6)).clamp(0, 1)
    d = torch.norm(com[:, None] - (a + t[..., None] * ab), dim=-1)       # [B, 3]
    single = up & (down.sum(dim=1, keepdim=True) == 2)                   # this foot alone up
    self.score += torch.exp(-torch.square(d) / std**2) * single.float()
    self.count += up.float()

    landed = sensor.compute_first_contact(dt=env.step_dt)
    real = landed & (self.peak >= min_height) & (sensor.data.last_air_time >= min_air)
    pay = torch.where(real, self.score / self.count.clamp(min=1.0), torch.zeros_like(self.score))
    self.score = torch.where(landed, torch.zeros_like(self.score), self.score)
    self.count = torch.where(landed, torch.zeros_like(self.count), self.count)
    self.peak = torch.where(landed, torch.zeros_like(self.peak), self.peak)
    return pay.sum(dim=1) * _moving(env, command_name, command_threshold).float()


def forward_speed(env: ManagerBasedRlEnv, cap: float = 1.5,
                  asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Body-frame forward velocity in m/s, clamped to [-cap, cap]: the faster, the more it pays.

  r87 (dash): measures the top speed the servos allow, with no command to track.
  """
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_lin_vel_b[:, 0].clamp(-cap, cap)


def lateral_speed_sq(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Squared body-frame sideways velocity (m/s)^2."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(asset.data.root_link_lin_vel_b[:, 1])


def knee_torque_excess(env: ManagerBasedRlEnv, limit: float,
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """Sum over the two main knees of relu(tau^2 - limit^2) (N m)^2: keeps their RMS torque near the
  servo's continuous rating (r67 0.45 N m, r87 0.48 vs ~0.35 estimated)."""
  a = env.scene[asset_cfg.name]
  names = list(a.actuator_names)
  ids = [names.index(n) for n in ("left_knee", "right_knee") if n in names]
  tau = a.data.actuator_force[:, ids]
  return (tau.square() - limit**2).clamp(min=0.0).sum(dim=1)
