"""Body-lean command: walk in any direction while holding a commanded trunk tilt.

The lean target is a point in the horizontal part of the gravity vector seen
from the trunk (projected gravity x, y). A trunk tilted by angle t toward
direction phi (0 = nose down, 90 deg = left side down, 180 = nose up,
270 = right side down) has projected gravity xy = sin(t) * (cos phi, sin phi).
This is independent of heading, so it combines freely with the twist command.

The maximum tilt ramps up with the global step counter (an in-term curriculum),
so early training sees a nearly level body.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


class LeanCommand(CommandTerm):
  cfg: LeanCommandCfg

  def __init__(self, cfg: LeanCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    self.target = torch.zeros(self.num_envs, 2, device=self.device)
    self.metrics["error_tilt_deg"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["max_tilt_deg"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self.target

  def max_tilt_deg(self) -> float:
    a, b = self.cfg.ramp_steps
    f = min(1.0, max(0.0, (self._env.common_step_counter - a) / max(1, b - a)))
    return self.cfg.start_tilt_deg + f * (self.cfg.max_tilt_deg - self.cfg.start_tilt_deg)

  def set(self, tilt_deg: float, direction_deg: float, env_ids: torch.Tensor | slice = slice(None)) -> None:
    """Set a fixed target (evaluation)."""
    s = math.sin(math.radians(tilt_deg))
    p = math.radians(direction_deg)
    self.target[env_ids, 0] = s * math.cos(p)
    self.target[env_ids, 1] = s * math.sin(p)

  def _update_metrics(self) -> None:
    max_steps = self.cfg.resampling_time_range[1] / self._env.step_dt
    g = self.robot.data.projected_gravity_b[:, :2]
    err = torch.rad2deg(torch.asin(torch.norm(g - self.target, dim=1).clamp(max=1.0)))
    self.metrics["error_tilt_deg"] += err / max_steps
    self.metrics["max_tilt_deg"][:] = self.max_tilt_deg()

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    tilt = torch.deg2rad(torch.rand(n, device=self.device) * self.max_tilt_deg())
    tilt[torch.rand(n, device=self.device) < self.cfg.rel_level_envs] = 0.0
    phi = torch.rand(n, device=self.device) * 2.0 * math.pi
    self.target[env_ids, 0] = torch.sin(tilt) * torch.cos(phi)
    self.target[env_ids, 1] = torch.sin(tilt) * torch.sin(phi)

  def _update_command(self) -> None:
    pass


@dataclass(kw_only=True)
class LeanCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  max_tilt_deg: float = 30.0
  start_tilt_deg: float = 5.0
  ramp_steps: tuple[int, int] = (0, 1)
  """Global env steps (common_step_counter) over which the max tilt grows."""
  rel_level_envs: float = 0.2
  """Fraction of resamples with a level body (tilt 0)."""

  def build(self, env: ManagerBasedRlEnv) -> LeanCommand:
    return LeanCommand(self, env)


def track_lean(env: ManagerBasedRlEnv, std: float, command_name: str,
               asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """exp(-|g_xy - target|^2 / std^2), g = projected gravity in the trunk frame."""
  asset: Entity = env.scene[asset_cfg.name]
  target = env.command_manager.get_command(command_name)
  err = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2] - target), dim=1)
  return torch.exp(-err / std**2)
