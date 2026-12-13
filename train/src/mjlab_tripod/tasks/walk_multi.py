"""Walk in any direction by imitation: one looping reference per travel direction.

MultiWalkCommand loads several tri_walk exports (``--dir``: the body keeps its heading and the
trunk travels at an angle to it) and gives every robot one of them at random at each reset. The
time arrays of all references are concatenated, so the walk_imitate reward terms index them as
usual through ``_i()``, which returns a position in the concatenated arrays.

Each reference loops one steady block of steps (``loop_steps`` in its JSON, default 3), starting
at ``loop_from_step`` in its JSON if given (pick a cycle where every foot lifts and the travel is
on course: r61's 45 deg loop had the right foot lifting 2 mm, its 0 deg loop headed -13 deg). Its travel
direction is ``travel_dir`` in the JSON (degrees from the body heading), else the direction of
the block's own travel; ``loop_straight`` removes the block's travel across that direction, and
its heading change, as WalkCommand does for straight walks.

Command vector (observed): the walk_imitate one (cycle phase, reference joints, swing foot, up)
plus (sin, cos) of the commanded travel direction.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from mjlab_tripod.tasks.walk_imitate import build_walk, find_cycle

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class MultiWalkCommand(CommandTerm):
  cfg: MultiWalkCommandCfg

  def __init__(self, cfg: MultiWalkCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    jn = list(self.robot.joint_names)
    dev = self.device
    paths = [Path(p) for p in cfg.keyframes.split(",") if p]
    arrs = {k: [] for k in "Q Z G XY YAW F U".split()}
    off, La, Lb, D, Dside, dyaw, tdir, Tn = [], [], [], [], [], [], [], []
    o = 0
    for p in paths:
      Q, Z, G, XY, YAW, F, U, S = build_walk(p, jn, env.step_dt)
      meta = json.loads(p.read_text())
      a, b = find_cycle(F, S, int(meta.get("loop_from_step", cfg.loop_from_step)), int(meta.get("loop_steps", 3)))
      d = XY[b] - XY[a]
      ang = math.radians(meta["travel_dir"]) if "travel_dir" in meta else math.atan2(d[1], d[0])
      u = (math.cos(ang), math.sin(ang))
      along = d[0] * u[0] + d[1] * u[1]
      side = (d[0] - along * u[0], d[1] - along * u[1]) if cfg.loop_straight else (0.0, 0.0)
      for k, v in zip("Q Z G XY YAW F U".split(), (Q, Z, G, XY, YAW, F, U)):
        arrs[k].append(torch.as_tensor(v))
      off.append(o); La.append(o + a); Lb.append(o + b); Tn.append(len(Q))
      D.append((d[0] - side[0], d[1] - side[1])); Dside.append(side)
      dyaw.append(float(YAW[b] - YAW[a]) if cfg.loop_straight else 0.0)
      tdir.append(ang)
      o += len(Q)
    cat = lambda k, dt: torch.cat(arrs[k]).to(dev, dt)
    self.Q, self.Z, self.G = cat("Q", torch.float32), cat("Z", torch.float32), cat("G", torch.float32)
    self.XY, self.YAW = cat("XY", torch.float32), cat("YAW", torch.float32)
    self.F, self.U = cat("F", torch.long), cat("U", torch.bool)
    t = lambda v, dt=torch.float32: torch.tensor(v, dtype=dt, device=dev)
    self.off_r, self.La_r, self.Lb_r, self.T_r = t(off, torch.long), t(La, torch.long), t(Lb, torch.long), t(Tn, torch.long)
    self.L_r = self.Lb_r - self.La_r
    self.D_r, self.Dside_r, self.dyaw_r, self.dir_r = t(D), t(Dside), t(dyaw), t(tdir)
    self.R = len(paths)
    self.T = int(self.T_r.max())           # eval_walk: frames per episode bound
    self.L = int(self.L_r[0])              # eval_walk: path smoothing window
    self.loop = True
    self.spawn_frame = True
    from mjlab_tripod.robot import PASSIVE_JOINTS
    self.actuated = torch.tensor([i for i, n in enumerate(jn) if n not in set(PASSIVE_JOINTS)], device=dev)
    n = self.num_envs
    self.t = torch.zeros(n, dtype=torch.long, device=dev)
    self.r = torch.randint(0, self.R, (n,), device=dev)
    if cfg.fixed_ref >= 0:
      self.r[:] = cfg.fixed_ref
    self.p0 = torch.zeros(n, 2, device=dev)
    self.h0 = torch.zeros(n, device=dev)
    self.need0 = torch.ones(n, dtype=torch.bool, device=dev)
    self.metrics["joint_err"] = torch.zeros(n, device=dev)
    self.metrics["xy_err"] = torch.zeros(n, device=dev)

  # ---- indexing ------------------------------------------------------------------------------
  def _local(self):
    """(cycles done, position in the concatenated arrays) for every env."""
    La = self.La_r[self.r] - self.off_r[self.r]
    Lb = self.Lb_r[self.r] - self.off_r[self.r]
    L = self.L_r[self.r]
    inloop = self.t >= Lb
    li = torch.where(inloop, La + torch.remainder(self.t - La, L), self.t)
    k = torch.where(inloop, torch.div(self.t - La, L, rounding_mode="floor"), 0)
    return k, self.off_r[self.r] + li

  def _i(self):
    return self._local()[1]

  def _cycles(self):
    return self._local()[0]

  def _ramp(self, i):
    return ((i - self.La_r[self.r]).clamp(min=0).float() / self.L_r[self.r]).clamp(max=1.0)

  # ---- targets -------------------------------------------------------------------------------
  def heading(self):
    q = self.robot.data.root_link_quat_w
    return torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))

  def travel_angle(self):
    """World angle of the commanded travel direction (spawn heading + the reference's direction)."""
    return self.h0 + self.dir_r[self.r]

  def ref_xy(self):
    k, i = self._local()
    return self.XY[i] - self._ramp(i)[:, None] * self.Dside_r[self.r] + k.float()[:, None] * self.D_r[self.r]

  def target_xy(self):
    xy = self.ref_xy()
    c, s = torch.cos(self.h0), torch.sin(self.h0)
    return self.p0 + torch.stack((c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]), dim=1)

  def target_yaw(self):
    i = self._i()
    return self.YAW[i] - self._ramp(i) * self.dyaw_r[self.r] + self.h0

  def ref_q(self):
    return self.Q[self._i()]

  @property
  def command(self) -> torch.Tensor:
    i = self._i()
    ph = 2 * math.pi * torch.remainder(i - self.La_r[self.r], self.L_r[self.r]).float() / self.L_r[self.r]
    f1 = torch.nn.functional.one_hot(self.F[i], 4).float()
    d = self.dir_r[self.r]
    return torch.cat((torch.sin(ph)[:, None], torch.cos(ph)[:, None], self.ref_q()[:, self.actuated],
                      f1, self.U[i].float()[:, None], torch.sin(d)[:, None], torch.cos(d)[:, None]), dim=1)

  def trunk_xy(self):
    return self.robot.data.root_link_pos_w[:, :2] - self._env.scene.env_origins[:, :2]

  def _update_metrics(self) -> None:
    q = self.robot.data.joint_pos[:, self.actuated]
    self.metrics["joint_err"] += (q - self.ref_q()[:, self.actuated]).abs().mean(dim=1) / self.T
    self.metrics["xy_err"] += torch.norm(self.trunk_xy() - self.target_xy(), dim=1) / self.T

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    self.t[env_ids] = 0
    if self.cfg.fixed_ref < 0:
      self.r[env_ids] = torch.randint(0, self.R, (len(env_ids),), device=self.device)
    self.need0[env_ids] = True

  def _update_command(self) -> None:
    if self.need0.any():
      rows = torch.nonzero(self.need0).squeeze(-1)
      self.p0[rows] = self.trunk_xy()[rows]
      self.h0[rows] = self.heading()[rows]
      self.need0[rows] = False
    self.t += 1


@dataclass(kw_only=True)
class MultiWalkCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  keyframes: str = ""           # comma-separated tri_walk exports, one per travel direction
  loop_from_step: int = 6
  loop_straight: bool = True
  fixed_ref: int = -1           # >= 0: every robot uses this reference (evaluation per direction)

  def build(self, env: ManagerBasedRlEnv) -> MultiWalkCommand:
    return MultiWalkCommand(self, env)
