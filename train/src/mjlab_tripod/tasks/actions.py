"""Joint position targets through a first-order low-pass filter.

target_k = target_{k-1} + alpha * (policy_target_k - target_{k-1}), once per
policy step (50 Hz). alpha 0.5 (cutoff ~5.5 Hz) passes the 1.25 Hz gait and
damps the 7 Hz foot tapping of r14; ~20 ms of lag (alpha 0.3, ~50 ms, in r17).
The same filter must run on the robot.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch

from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction


@dataclass(kw_only=True)
class FilteredJointPositionActionCfg(JointPositionActionCfg):
  alpha: float = 0.3

  def build(self, env) -> FilteredJointPositionAction:
    return FilteredJointPositionAction(self, env)


class FilteredJointPositionAction(JointPositionAction):
  def __init__(self, cfg: FilteredJointPositionActionCfg, env):
    super().__init__(cfg=cfg, env=env)
    self._alpha = cfg.alpha
    self._filtered = torch.zeros_like(self._raw_actions) + self._offset

  def process_actions(self, actions: torch.Tensor):
    super().process_actions(actions)
    self._filtered = self._filtered + self._alpha * (self._processed_actions - self._filtered)
    self._processed_actions = self._filtered

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)
    # Start from the current joint positions, so a reset pose is not yanked.
    self._filtered[env_ids] = self._entity.data.joint_pos[env_ids][:, self._target_ids]


def filtered(cfg: JointPositionActionCfg, alpha: float) -> FilteredJointPositionActionCfg:
  """Same action config, with the filter."""
  kw = {f.name: getattr(cfg, f.name) for f in fields(cfg) if f.init}
  return FilteredJointPositionActionCfg(**kw, alpha=alpha)


@dataclass(kw_only=True)
class RampedJointPositionActionCfg(FilteredJointPositionActionCfg):
  """Filtered targets whose offset moves from the reset pose to the default pose over ramp_s
  (smoothstep), the policy's residual on top. Stand-up: SPIDER -> two-leg stance."""
  ramp_s: float = 1.5

  def build(self, env) -> RampedJointPositionAction:
    return RampedJointPositionAction(self, env)


class RampedJointPositionAction(FilteredJointPositionAction):
  def __init__(self, cfg: RampedJointPositionActionCfg, env):
    super().__init__(cfg=cfg, env=env)
    self._ramp_s = cfg.ramp_s
    self._env = env
    self._goal = self._offset.clone() if torch.is_tensor(self._offset) else self._offset
    self._start = torch.zeros_like(self._raw_actions) + self._goal

  def process_actions(self, actions: torch.Tensor):
    t = self._env.episode_length_buf.float() * self._env.step_dt
    u = (t / self._ramp_s).clamp(0.0, 1.0)[:, None]
    u = u * u * (3 - 2 * u)
    self._offset = self._start + u * (self._goal - self._start)
    super().process_actions(actions)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)
    self._start[env_ids] = self._entity.data.joint_pos[env_ids][:, self._target_ids]


def ramped(cfg: JointPositionActionCfg, alpha: float, ramp_s: float) -> RampedJointPositionActionCfg:
  kw = {f.name: getattr(cfg, f.name) for f in fields(cfg) if f.init and f.name not in ("alpha", "ramp_s")}
  return RampedJointPositionActionCfg(**kw, alpha=alpha, ramp_s=ramp_s)
