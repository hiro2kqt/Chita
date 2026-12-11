"""Reach by imitation: follow precomputed key-pose trajectories.

scripts/reach_keyframes.py finds, per foot and reach direction, statically
balanced key poses (shift the hips over two feet, lift the third, reach it,
place it, lift it back, return, put it down, unshift) with the stance feet
planted, and waypoints between them. This command turns those into a
reference trajectory in time per (foot, direction) and steps through it; the
rewards pay for following it (joints, trunk height and tilt, which feet touch).

Command vector (observed): foot one-hot (3), direction one-hot (3), phase in
[0, 1], the reference joint positions of the actuated joints, and whether the
named foot should be up (1).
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

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

FEET = ("left", "right", "rear")
DIRS = ("out", "ccw", "cw")
# seconds per segment of a reach cycle, and whether the named foot is up in it
SEGMENTS = (("shift", 1.5, False), ("lift", 1.0, True), ("reach", 1.25, True), ("place", 1.0, False),
            ("hold", 0.5, False), ("lift back", 1.0, True), ("return", 1.25, True), ("down", 1.0, False),
            ("unshift", 1.5, False))


def _rotvec_gravity_xy(rv: np.ndarray) -> np.ndarray:
  """Projected gravity xy in the trunk frame for a trunk rotation vector."""
  ang = np.linalg.norm(rv)
  if ang < 1e-9:
    return np.zeros(2)
  k = rv / ang
  K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
  R = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
  return (R.T @ np.array([0.0, 0.0, -1.0]))[:2]


def build_trajectories(path: Path, joint_names: list[str], dt: float):
  """Reference arrays [foot, dir, T, ...] from a reach_keyframes.json."""
  data = json.loads(Path(path).read_text())
  names = data["joint_names"]
  col = [names.index(n) for n in joint_names]
  segs = data["segments"]
  # Group the scripted sequence per (foot, dir): shift, lift, reach d, place d,
  # (hold), lift back, return, down, unshift.
  out = {}
  for f, foot in enumerate(FEET):
    mine = [s for s in segs if s["phase"].startswith(f"{foot}:")]
    get = lambda key: next(s for s in mine if s["phase"] == f"{foot}: {key}")
    for d, dname in enumerate(DIRS):
      try:
        reach_i = next(i for i, s in enumerate(mine) if s["phase"].startswith(f"{foot}: reach {dname} "))
      except StopIteration:
        continue  # no balanced reach in this direction: skipped by the command
      parts = {"shift": get("shift"), "lift": get("lift"), "reach": mine[reach_i],
               "place": mine[reach_i + 1], "lift back": mine[reach_i + 2], "return": mine[reach_i + 3],
               "down": get("down"), "unshift": get("unshift")}
      parts["hold"] = {"waypoints": [parts["place"]["waypoints"][-1]]}
      q, z, g, up = [], [], [], []
      prev = np.array(parts["shift"]["waypoints"][0])  # first waypoint ~ SPIDER
      for name, secs, foot_up in SEGMENTS:
        pts = np.array([prev] + [np.array(w) for w in parts[name]["waypoints"]])
        n = int(round(secs / dt))
        for k in range(n):
          s = (k + 1) / n
          s = s * s * (3 - 2 * s)
          u = s * (len(pts) - 1)
          i0 = min(int(u), len(pts) - 2)
          x = pts[i0] + (u - i0) * (pts[i0 + 1] - pts[i0])
          q.append(x[6:][col])
          z.append(x[2])
          g.append(_rotvec_gravity_xy(x[3:6]))
          up.append(foot_up and not (name == "place" and k > 0.7 * n))
        prev = pts[-1]
      out[(f, d)] = (np.array(q), np.array(z), np.array(g), np.array(up))
  T = max(v[0].shape[0] for v in out.values())
  nj = len(joint_names)
  Q = np.zeros((3, 3, T, nj)); Z = np.zeros((3, 3, T)); G = np.zeros((3, 3, T, 2)); U = np.zeros((3, 3, T), bool)
  valid = np.zeros((3, 3), bool)
  for (f, d), (q, z, g, up) in out.items():
    L = q.shape[0]
    Q[f, d, :L], Z[f, d, :L], G[f, d, :L], U[f, d, :L] = q, z, g, up
    Q[f, d, L:], Z[f, d, L:], G[f, d, L:] = q[-1], z[-1], g[-1]
    valid[f, d] = True
  return Q, Z, G, U, valid, T


class ImitateCommand(CommandTerm):
  cfg: ImitateCommandCfg

  def __init__(self, cfg: ImitateCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    jn = list(self.robot.joint_names)
    Q, Z, G, U, valid, T = build_trajectories(Path(cfg.keyframes), jn, env.step_dt)
    dev = self.device
    self.Q = torch.tensor(Q, dtype=torch.float32, device=dev)
    self.Z = torch.tensor(Z, dtype=torch.float32, device=dev)
    self.G = torch.tensor(G, dtype=torch.float32, device=dev)
    self.U = torch.tensor(U, device=dev)
    self.valid = torch.tensor(valid, device=dev)
    self.T = T
    self.duration = T * env.step_dt
    from mjlab_tripod.robot import PASSIVE_JOINTS
    passive = set(cfg.passive_joints) | set(PASSIVE_JOINTS)
    self.actuated = torch.tensor([i for i, n in enumerate(jn) if n not in passive], device=dev)
    self.foot = torch.zeros(self.num_envs, dtype=torch.long, device=dev)
    self.dir = torch.zeros(self.num_envs, dtype=torch.long, device=dev)
    self.t = torch.zeros(self.num_envs, dtype=torch.long, device=dev)
    self.metrics["joint_err"] = torch.zeros(self.num_envs, device=dev)

  # reference at the current step
  def ref_q(self) -> torch.Tensor:
    return self.Q[self.foot, self.dir, self.t.clamp(max=self.T - 1)]

  def ref_z(self) -> torch.Tensor:
    return self.Z[self.foot, self.dir, self.t.clamp(max=self.T - 1)]

  def ref_g(self) -> torch.Tensor:
    return self.G[self.foot, self.dir, self.t.clamp(max=self.T - 1)]

  def ref_up(self) -> torch.Tensor:
    return self.U[self.foot, self.dir, self.t.clamp(max=self.T - 1)]

  @property
  def command(self) -> torch.Tensor:
    f1 = torch.nn.functional.one_hot(self.foot, 3).float()
    d1 = torch.nn.functional.one_hot(self.dir, 3).float()
    phase = (self.t.float() / self.T)[:, None]
    q = self.ref_q()[:, self.actuated]
    return torch.cat((f1, d1, phase, q, self.ref_up().float()[:, None]), dim=1)

  def set(self, foot: int, direction: int, env_ids=slice(None), t: int = 0) -> None:
    self.foot[env_ids] = foot
    self.dir[env_ids] = direction
    self.t[env_ids] = t

  def _update_metrics(self) -> None:
    q = self.robot.data.joint_pos[:, self.actuated]
    err = (q - self.ref_q()[:, self.actuated]).abs().mean(dim=1)
    self.metrics["joint_err"] += err / self.T

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    pairs = self.valid.nonzero()                                   # [P, 2]
    pick = pairs[torch.randint(0, len(pairs), (n,), device=self.device)]
    self.foot[env_ids] = pick[:, 0]
    self.dir[env_ids] = pick[:, 1]
    self.t[env_ids] = 0

  def _update_command(self) -> None:
    self.t += 1


@dataclass(kw_only=True)
class ImitateCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  keyframes: str = ""
  passive_joints: tuple[str, ...] = ()  # filled from the robot model (robot.PASSIVE_JOINTS)

  def build(self, env: ManagerBasedRlEnv) -> ImitateCommand:
    return ImitateCommand(self, env)


_ROBOT = SceneEntityCfg("robot")


def imitate_joints(env: ManagerBasedRlEnv, command_name: str, std: float = 0.2,
                   asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """exp(-mean squared joint error over actuated joints / std^2)."""
  term: ImitateCommand = env.command_manager.get_term(command_name)
  q = env.scene[asset_cfg.name].data.joint_pos[:, term.actuated]
  err = torch.mean(torch.square(q - term.ref_q()[:, term.actuated]), dim=1)
  return torch.exp(-err / std**2)


def imitate_trunk(env: ManagerBasedRlEnv, command_name: str, z_std: float = 0.01, g_std: float = 0.05,
                  asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Half trunk height, half trunk tilt (projected gravity xy) against the reference."""
  term: ImitateCommand = env.command_manager.get_term(command_name)
  a: Entity = env.scene[asset_cfg.name]
  ez = torch.square(a.data.root_link_pos_w[:, 2] - term.ref_z())
  eg = torch.sum(torch.square(a.data.projected_gravity_b[:, :2] - term.ref_g()), dim=1)
  return 0.5 * torch.exp(-ez / z_std**2) + 0.5 * torch.exp(-eg / g_std**2)


def imitate_contacts(env: ManagerBasedRlEnv, command_name: str, sensor_name: str) -> torch.Tensor:
  """Share of feet whose ground contact matches the reference (named foot up or down, others down)."""
  term: ImitateCommand = env.command_manager.get_term(command_name)
  sensor: ContactSensor = env.scene[sensor_name]
  down = sensor.data.found > 0                                      # [B, 3]
  want_down = torch.ones_like(down)
  ar = torch.arange(down.shape[0], device=down.device)
  want_down[ar, term.foot] = ~term.ref_up()
  return (down == want_down).float().mean(dim=1)


def stance_slip(env: ManagerBasedRlEnv, sensor_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Sum of squared horizontal sole speeds of feet on the ground."""
  a: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  v = a.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
  return torch.sum(torch.square(v).sum(-1) * (sensor.data.found > 0).float(), dim=1)
