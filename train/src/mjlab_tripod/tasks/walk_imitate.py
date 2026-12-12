"""Walk by imitation: follow the rolling-triangle crawl computed by scripts/tri_walk.py.

tri_walk.py --export writes the poses it played (planner IK, before servo-sag
compensation) as a list of segments: per step a CoM move with three feet down,
then the swing of one foot (lift, carry, put down), with their durations. This
command plays them back in time as a reference; the rewards pay for following
it: joints, trunk height and tilt, which feet touch (the swing foot of the
current step up, the others down) and where the trunk is (x, y and yaw
against the reference, relative to the env origin), so the policy has to walk,
not only move its legs in place.

Command vector (observed): phase (sin, cos over the whole reference), the
reference joint positions of the actuated joints, the swing foot one-hot
(4: left, right, rear, none) and whether it should be up (1).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

from mjlab_tripod.tasks.imitate import _rotvec_gravity_xy

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def build_walk(path: Path, joint_names: list[str], dt: float):
  """Reference arrays over time: Q [T, nj], Z, G [T, 2], XY [T, 2], YAW, F (swing foot or 3), U."""
  data = json.loads(Path(path).read_text())
  col = [data["joint_names"].index(n) for n in joint_names]
  segs = data["segments"]
  Q, Z, G, XY, YAW, F, U = [], [], [], [], [], [], []
  prev = np.array(segs[0]["waypoints"][0])
  x0 = prev[:2].copy()
  for s in segs:
    pts = np.array([prev] + [np.array(w) for w in s["waypoints"]])
    n = max(1, int(round(s["secs"] / dt)))
    for k in range(n):
      u = (k + 1) / n * (len(pts) - 1)
      i0 = min(int(u), len(pts) - 2)
      x = pts[i0] + (u - i0) * (pts[i0 + 1] - pts[i0])
      Q.append(x[6:][col])
      Z.append(x[2])
      G.append(_rotvec_gravity_xy(x[3:6]))
      XY.append(x[:2] - x0)
      YAW.append(x[5])  # rotation vector z ~ yaw for a near-level trunk
      F.append(3 if s["foot"] is None else int(s["foot"]))
      U.append(bool(s["up"]) and (s["kind"] != "down" or k < 0.6 * n))
    prev = pts[-1]
  return (np.array(Q), np.array(Z), np.array(G), np.array(XY), np.array(YAW), np.array(F), np.array(U))


class WalkCommand(CommandTerm):
  cfg: WalkCommandCfg

  def __init__(self, cfg: WalkCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    jn = list(self.robot.joint_names)
    Q, Z, G, XY, YAW, F, U = build_walk(Path(cfg.keyframes), jn, env.step_dt)
    dev = self.device
    t = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=dev)
    self.Q, self.Z, self.G, self.XY, self.YAW = t(Q), t(Z), t(G), t(XY), t(YAW)
    self.F, self.U = t(F, torch.long), t(U, torch.bool)
    self.T = len(Q)
    self.duration = self.T * env.step_dt
    from mjlab_tripod.robot import PASSIVE_JOINTS
    self.actuated = torch.tensor([i for i, n in enumerate(jn) if n not in set(PASSIVE_JOINTS)], device=dev)
    self.t = torch.zeros(self.num_envs, dtype=torch.long, device=dev)
    self.metrics["joint_err"] = torch.zeros(self.num_envs, device=dev)
    self.metrics["xy_err"] = torch.zeros(self.num_envs, device=dev)

  def _i(self):
    return self.t.clamp(max=self.T - 1)

  def ref_q(self):
    return self.Q[self._i()]

  @property
  def command(self) -> torch.Tensor:
    ph = 2 * math.pi * self.t.float() / self.T
    f1 = torch.nn.functional.one_hot(self.F[self._i()], 4).float()
    return torch.cat((torch.sin(ph)[:, None], torch.cos(ph)[:, None], self.ref_q()[:, self.actuated],
                      f1, self.U[self._i()].float()[:, None]), dim=1)

  def trunk_xy(self):
    return self.robot.data.root_link_pos_w[:, :2] - self._env.scene.env_origins[:, :2]

  def _update_metrics(self) -> None:
    q = self.robot.data.joint_pos[:, self.actuated]
    self.metrics["joint_err"] += (q - self.ref_q()[:, self.actuated]).abs().mean(dim=1) / self.T
    self.metrics["xy_err"] += torch.norm(self.trunk_xy() - self.XY[self._i()], dim=1) / self.T

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    self.t[env_ids] = 0

  def _update_command(self) -> None:
    self.t += 1


@dataclass(kw_only=True)
class WalkCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  keyframes: str = ""

  def build(self, env: ManagerBasedRlEnv) -> WalkCommand:
    return WalkCommand(self, env)


_ROBOT = SceneEntityCfg("robot")


def walk_joints(env: ManagerBasedRlEnv, command_name: str, std: float = 0.2) -> torch.Tensor:
  term: WalkCommand = env.command_manager.get_term(command_name)
  q = term.robot.data.joint_pos[:, term.actuated]
  return torch.exp(-torch.mean(torch.square(q - term.ref_q()[:, term.actuated]), dim=1) / std**2)


def walk_trunk(env: ManagerBasedRlEnv, command_name: str, z_std: float = 0.01, g_std: float = 0.05) -> torch.Tensor:
  term: WalkCommand = env.command_manager.get_term(command_name)
  i = term._i()
  ez = torch.square(term.robot.data.root_link_pos_w[:, 2] - term.Z[i])
  eg = torch.sum(torch.square(term.robot.data.projected_gravity_b[:, :2] - term.G[i]), dim=1)
  return 0.5 * torch.exp(-ez / z_std**2) + 0.5 * torch.exp(-eg / g_std**2)


def walk_position(env: ManagerBasedRlEnv, command_name: str, std: float = 0.03) -> torch.Tensor:
  """Trunk xy against the reference (relative to the env origin)."""
  term: WalkCommand = env.command_manager.get_term(command_name)
  e = torch.sum(torch.square(term.trunk_xy() - term.XY[term._i()]), dim=1)
  return torch.exp(-e / std**2)


def walk_heading(env: ManagerBasedRlEnv, command_name: str, std: float = 0.1) -> torch.Tensor:
  term: WalkCommand = env.command_manager.get_term(command_name)
  q = term.robot.data.root_link_quat_w  # w, x, y, z
  yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  e = torch.atan2(torch.sin(yaw - term.YAW[term._i()]), torch.cos(yaw - term.YAW[term._i()]))
  return torch.exp(-torch.square(e) / std**2)


def walk_contacts(env: ManagerBasedRlEnv, command_name: str, sensor_name: str) -> torch.Tensor:
  """Share of feet whose ground contact matches: the swing foot up when it should be, the others down."""
  term: WalkCommand = env.command_manager.get_term(command_name)
  sensor: ContactSensor = env.scene[sensor_name]
  down = sensor.data.found > 0                                      # [B, 3]
  want = torch.ones_like(down)
  i = term._i()
  f, up = term.F[i], term.U[i]
  rows = torch.nonzero(f < 3).squeeze(-1)
  want[rows, f[rows]] = ~up[rows]
  return (down == want).float().mean(dim=1)


def walk_lift(env: ManagerBasedRlEnv, command_name: str, sensor_name: str, min_height: float = 0.01) -> torch.Tensor:
  """1 when the reference has a foot up and that foot is really off the ground (>= min_height), else 0."""
  term: WalkCommand = env.command_manager.get_term(command_name)
  sensor: ContactSensor = env.scene[sensor_name]
  i = term._i()
  f, up = term.F[i], term.U[i]
  rows = torch.nonzero((f < 3) & up).squeeze(-1)
  out = torch.zeros(term.num_envs, device=term.device)
  if len(rows):
    heights = env.scene["foot_height_scan"].data.heights
    free = (sensor.data.found[rows, f[rows]] == 0) & (heights[rows, f[rows]] >= min_height)
    out[rows] = free.float()
  return out
