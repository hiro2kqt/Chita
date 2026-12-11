"""Joint position targets through a first-order low-pass filter.

target_k = target_{k-1} + alpha * (policy_target_k - target_{k-1}), once per
policy step (50 Hz). alpha 0.3 passes the 1.25 Hz gait almost unchanged
(cutoff ~2.8 Hz) and damps 7 Hz foot tapping (r14) to about a third. Adds
~50 ms of lag; the same filter must run on the robot.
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
