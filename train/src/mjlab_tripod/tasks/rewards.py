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


def _phase(env: ManagerBasedRlEnv) -> torch.Tensor:
  t = env.episode_length_buf.float() * env.step_dt
  return torch.remainder(t * GAIT_FREQ, 1.0)


def gait_clock(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Observation: [sin, cos] of the gait phase."""
  p = 2.0 * torch.pi * _phase(env)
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
