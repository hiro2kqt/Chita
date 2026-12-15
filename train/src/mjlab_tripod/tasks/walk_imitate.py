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

V4 options (WalkCommandCfg): loop=True repeats one steady three-step cycle of
the reference after its first steps (the trunk target moves on by the cycle's
travel each time), so episodes can be longer than the reference; the phase is
then the cycle phase. spawn_frame=True expresses the trunk xy and heading
targets in each robot's spawn frame (robots spawn at random yaw).
"""

from __future__ import annotations

import json
import math
import re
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
  Q, Z, G, XY, YAW, F, U, S = [], [], [], [], [], [], [], []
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
      m = re.match(r"step (\d+):", s["phase"])
      S.append(int(m.group(1)) if m else 0)
    prev = pts[-1]
  return (np.array(Q), np.array(Z), np.array(G), np.array(XY), np.array(YAW), np.array(F), np.array(U),
          np.array(S))


def find_cycle(F: np.ndarray, S: np.ndarray, first: int, n: int = 3) -> tuple[int, int]:
  """Sample range [a, b) of the first n consecutive steps >= first: three steps with three different
  swing feet (n=3), or a symmetrised two-cycle block (n=6, see scripts/ref_mirror.py)."""
  steps = sorted(set(S.tolist()) - {0})
  foot = {k: int(F[(S == k) & (F < 3)][0]) for k in steps if ((S == k) & (F < 3)).any()}
  for k in steps:
    if k >= first and all(j in foot for j in range(k, k + n)) and (k + n) in steps \
        and len({foot[k], foot[k + 1], foot[k + 2]}) == 3:
      return int(np.argmax(S == k)), int(np.argmax(S == k + n))
  raise ValueError(f"no three-step cycle from step {first}")


class WalkCommand(CommandTerm):
  cfg: WalkCommandCfg

  def __init__(self, cfg: WalkCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    jn = list(self.robot.joint_names)
    Q, Z, G, XY, YAW, F, U, S = build_walk(Path(cfg.keyframes), jn, env.step_dt)
    dev = self.device
    t = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=dev)
    self.Q, self.Z, self.G, self.XY, self.YAW = t(Q), t(Z), t(G), t(XY), t(YAW)
    self.F, self.U = t(F, torch.long), t(U, torch.bool)
    self.T = len(Q)
    self.duration = self.T * env.step_dt
    from mjlab_tripod.robot import PASSIVE_JOINTS
    self.actuated = torch.tensor([i for i, n in enumerate(jn) if n not in set(PASSIVE_JOINTS)], device=dev)
    self.t = torch.zeros(self.num_envs, dtype=torch.long, device=dev)
    self.loop = cfg.loop
    if self.loop:
      n = int(json.loads(Path(cfg.keyframes).read_text()).get("loop_steps", 3))
      self.La, self.Lb = find_cycle(F, S, cfg.loop_from_step, n)
      self.L = self.Lb - self.La
      self.D = self.XY[self.Lb] - self.XY[self.La]  # trunk travel per cycle
      self.D_side = torch.zeros_like(self.D)
      if cfg.loop_straight:  # remove the cycle's sideways travel so the loop runs straight ahead
        self.D_side[1] = self.D[1]
        self.D = self.D - self.D_side
      self.dyaw = float(self.YAW[self.Lb] - self.YAW[self.La]) if cfg.loop_straight_yaw else 0.0
      self.rotate = cfg.loop_rotate
      if self.rotate:  # turning gaits: every loop starts where the last ended, turned by its heading change
        th = float(self.YAW[self.Lb] - self.YAW[self.La])
        K = 256
        self.th_k = torch.arange(K, device=dev, dtype=torch.float32) * th
        Pk = torch.zeros(K, 2, device=dev)
        dx, dy = float(self.D[0]), float(self.D[1])
        for k in range(1, K):
          c, s_ = math.cos((k - 1) * th), math.sin((k - 1) * th)
          Pk[k] = Pk[k - 1] + torch.tensor([c * dx - s_ * dy, s_ * dx + c * dy], device=dev)
        self.P_k = Pk
    self.spawn_frame = cfg.spawn_frame
    self.p0 = torch.zeros(self.num_envs, 2, device=dev)
    self.h0 = torch.zeros(self.num_envs, device=dev)
    self.need0 = torch.ones(self.num_envs, dtype=torch.bool, device=dev)
    self.metrics["joint_err"] = torch.zeros(self.num_envs, device=dev)
    self.metrics["xy_err"] = torch.zeros(self.num_envs, device=dev)

  def _i(self):
    if not self.loop:
      return self.t.clamp(max=self.T - 1)
    return torch.where(self.t < self.Lb, self.t, self.La + torch.remainder(self.t - self.La, self.L))

  def _cycles(self):
    return torch.where(self.t < self.Lb, 0, torch.div(self.t - self.La, self.L, rounding_mode="floor"))

  def heading(self):
    q = self.robot.data.root_link_quat_w  # w, x, y, z
    return torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))

  def ref_xy(self):
    """Reference trunk xy from the start (reference frame), looping cycles included."""
    i = self._i()
    xy = self.XY[i]
    if self.loop and self.rotate:
      k = self._cycles().clamp(max=self.P_k.shape[0] - 1)
      th = self.th_k[k]
      rel = xy - self.XY[self.La]
      c, s_ = torch.cos(th), torch.sin(th)
      rot = torch.stack((c * rel[:, 0] - s_ * rel[:, 1], s_ * rel[:, 0] + c * rel[:, 1]), dim=1)
      return torch.where((k > 0)[:, None], self.XY[self.La] + self.P_k[k] + rot, xy)
    if self.loop:
      # inside the cycle, take the sideways travel off linearly (0 at its start, all of it at its end)
      ramp = ((i - self.La).clamp(min=0).float() / self.L).clamp(max=1.0)
      xy = xy - ramp[:, None] * self.D_side + self._cycles().float()[:, None] * self.D
    return xy

  def target_xy(self):
    """Where the trunk should be, relative to the env origin."""
    xy = self.ref_xy()
    if not self.spawn_frame:
      return xy
    c, s = torch.cos(self.h0), torch.sin(self.h0)
    return self.p0 + torch.stack((c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]), dim=1)

  def target_yaw(self):
    i = self._i()
    yaw = self.YAW[i]
    if self.loop and self.rotate:
      yaw = yaw + self.th_k[self._cycles().clamp(max=self.th_k.shape[0] - 1)]
    elif self.loop and self.dyaw:  # take the cycle's heading change off linearly, like its sideways travel
      yaw = yaw - ((i - self.La).clamp(min=0).float() / self.L).clamp(max=1.0) * self.dyaw
    return yaw + (self.h0 if self.spawn_frame else 0.0)

  def ref_q(self):
    return self.Q[self._i()]

  @property
  def command(self) -> torch.Tensor:
    if self.loop:
      ph = 2 * math.pi * torch.remainder(self._i() - self.La, self.L).float() / self.L
    else:
      ph = 2 * math.pi * self.t.float() / self.T
    f1 = torch.nn.functional.one_hot(self.F[self._i()], 4).float()
    return torch.cat((torch.sin(ph)[:, None], torch.cos(ph)[:, None], self.ref_q()[:, self.actuated],
                      f1, self.U[self._i()].float()[:, None]), dim=1)

  def trunk_xy(self):
    return self.robot.data.root_link_pos_w[:, :2] - self._env.scene.env_origins[:, :2]

  def _update_metrics(self) -> None:
    q = self.robot.data.joint_pos[:, self.actuated]
    self.metrics["joint_err"] += (q - self.ref_q()[:, self.actuated]).abs().mean(dim=1) / self.T
    self.metrics["xy_err"] += torch.norm(self.trunk_xy() - self.target_xy(), dim=1) / self.T

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    self.t[env_ids] = 0
    self.need0[env_ids] = True

  def _update_command(self) -> None:
    if self.need0.any():  # spawn frame: the pose right after the reset
      rows = torch.nonzero(self.need0).squeeze(-1)
      self.p0[rows] = self.trunk_xy()[rows]
      self.h0[rows] = self.heading()[rows]
      self.need0[rows] = False
    self.t += 1


@dataclass(kw_only=True)
class WalkCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  keyframes: str = ""
  loop: bool = False
  loop_from_step: int = 6
  loop_straight: bool = False
  loop_straight_yaw: bool = False
  loop_rotate: bool = False
  spawn_frame: bool = False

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


def walk_position(env: ManagerBasedRlEnv, command_name: str, std: float = 0.03,
                  lat_std: float | None = None) -> torch.Tensor:
  """Trunk xy against the reference (relative to the env origin). lat_std: a separate, usually
  tighter width for the sideways error in the spawn frame (std then applies along the walk)."""
  term: WalkCommand = env.command_manager.get_term(command_name)
  d = term.trunk_xy() - term.target_xy()
  if lat_std is None:
    return torch.exp(-torch.sum(torch.square(d), dim=1) / std**2)
  a = term.travel_angle() if hasattr(term, "travel_angle") else term.h0  # along / across the travel
  c, s = torch.cos(a), torch.sin(a)
  fwd, lat = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
  return torch.exp(-torch.square(fwd) / std**2 - torch.square(lat) / lat_std**2)


def walk_heading(env: ManagerBasedRlEnv, command_name: str, std: float = 0.1) -> torch.Tensor:
  term: WalkCommand = env.command_manager.get_term(command_name)
  d = term.heading() - term.target_yaw()
  e = torch.atan2(torch.sin(d), torch.cos(d))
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


def walk_lift(env: ManagerBasedRlEnv, command_name: str, sensor_name: str, min_height: float = 0.01,
              foot_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> torch.Tensor:
  """foot_weights[f] when the reference has foot f up and it is really off the ground (>= min_height), else 0."""
  term: WalkCommand = env.command_manager.get_term(command_name)
  sensor: ContactSensor = env.scene[sensor_name]
  i = term._i()
  f, up = term.F[i], term.U[i]
  rows = torch.nonzero((f < 3) & up).squeeze(-1)
  out = torch.zeros(term.num_envs, device=term.device)
  if len(rows):
    heights = env.scene["foot_height_scan"].data.heights
    free = (sensor.data.found[rows, f[rows]] == 0) & (heights[rows, f[rows]] >= min_height)
    out[rows] = free.float() * torch.tensor(foot_weights, device=term.device)[f[rows]]
  return out


def walk_knee_inward(env: ManagerBasedRlEnv, command_name: str, tol: float = 0.005) -> torch.Tensor:
  """(inward / tol)^2 summed over the two front legs: how far each knee sits toward the trunk
  centre from its hip-ankle line (knock-knee); 0 when the knee is on the line or outward."""
  term: WalkCommand = env.command_manager.get_term(command_name)
  if not hasattr(term, "_knee_ids"):
    names = [f"{s}_{b}" for s in ("left", "right") for b in ("thigh", "shank", "foot")] + ["trunk_base"]
    term._knee_ids = torch.tensor(term.robot.find_bodies(names, preserve_order=True)[0], device=term.device)
  pos = term.robot.data.body_link_pos_w[:, term._knee_ids]  # [B, 7, 3]
  out = torch.zeros(term.num_envs, device=term.device)
  for leg in range(2):
    hip, knee, ank = pos[:, 3 * leg], pos[:, 3 * leg + 1], pos[:, 3 * leg + 2]
    u = ank - hip
    u = u / u.norm(dim=1, keepdim=True).clamp(min=1e-6)
    off = (knee - hip) - ((knee - hip) * u).sum(dim=1, keepdim=True) * u
    c = (pos[:, 6] - hip)[:, :2]
    c = c / c.norm(dim=1, keepdim=True).clamp(min=1e-6)
    inward = (off[:, :2] * c).sum(dim=1)
    out += torch.square(torch.clamp(inward, min=0.0) / tol)
  return out


TAIL_TWIST_JOINTS = ("rear_hip_yaw", "rear_hip_roll", "rear_foot_roll")


def tail_twist(env: ManagerBasedRlEnv, sensor_name: str, stance_scale: float = 1.0,
               swing_scale: float = 0.25) -> torch.Tensor:
  """Squared speed of the tail's twisting joints (hip yaw, hip roll, T-bar roll), weighted more
  while the tail foot is on the ground (twisting there only wrings the body and slides the
  foot) than while it swings (it has to change pose to step)."""
  robot = env.scene["robot"]
  if not hasattr(env, "_tail_twist_ids"):
    env._tail_twist_ids = torch.tensor(robot.find_joints(TAIL_TWIST_JOINTS, preserve_order=True)[0],
                                       device=env.device)
  qd = robot.data.joint_vel[:, env._tail_twist_ids]
  down = env.scene[sensor_name].data.found[:, 2] > 0
  scale = torch.where(down, stance_scale, swing_scale)
  return scale * torch.sum(torch.square(qd), dim=1)


def walk_heading_sq(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Squared heading error (rad^2) against the reference: with a negative weight it pulls back
  from any error, large or small (an exp() term with a narrow width goes flat once the error
  is large, and r43's robots then turned 30 deg freely)."""
  term: WalkCommand = env.command_manager.get_term(command_name)
  d = term.heading() - term.target_yaw()
  return torch.square(torch.atan2(torch.sin(d), torch.cos(d)))


def walk_heading_obs(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Observation: heading error against the reference as (sin, cos). On the robot this is the IMU
  yaw since the walk started minus the planned heading; without it the policy cannot tell how far
  it has turned, and every walk drifted 10-70 deg."""
  term: WalkCommand = env.command_manager.get_term(command_name)
  d = term.heading() - term.target_yaw()
  return torch.stack((torch.sin(d), torch.cos(d)), dim=1)


def walk_lateral_sq(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Squared sideways error (m^2) against the reference path in the spawn frame: with a negative
  weight it pulls back from any sideways offset (the 3 cm exp() width went flat at r54/r55's
  steady 11 cm crab to the left)."""
  term: WalkCommand = env.command_manager.get_term(command_name)
  d = term.trunk_xy() - term.target_xy()
  a = term.travel_angle() if hasattr(term, "travel_angle") else term.h0  # across the travel direction
  c, s = torch.cos(a), torch.sin(a)
  return torch.square(-s * d[:, 0] + c * d[:, 1])


def walk_travel_speed(env: ManagerBasedRlEnv, command_name: str, cap: float = 0.06) -> torch.Tensor:
  """Trunk speed (m/s) along the commanded travel direction, clipped to [-cap, cap].

  r86 (free speed): with the along-track position term off, this pays for getting ahead of the
  reference instead of holding its pace; sideways and heading stay penalised.
  """
  term: WalkCommand = env.command_manager.get_term(command_name)
  a = term.travel_angle() if hasattr(term, "travel_angle") else term.h0
  v = term.robot.data.root_link_lin_vel_w[:, :2]
  return (torch.cos(a) * v[:, 0] + torch.sin(a) * v[:, 1]).clamp(-cap, cap)
