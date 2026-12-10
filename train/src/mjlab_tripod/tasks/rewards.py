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
