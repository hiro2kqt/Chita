"""Reach task: shift the hips over two feet, lift the third, reach it out.

Each command names one foot (left, right, rear) and a direction for it: "out"
(away from the body along that leg) or swung around the body, "ccw" / "cw". The
robot keeps the SPIDER stance, pushes its hips until the whole-body CoM sits on
the line between the two other feet or a little past it (away from the lifted
foot), lifts the named foot, holds it up, moves it in the commanded direction
and puts it down: the farther along that direction it lands, the more it earns.
After a landing (or 4-6 s) a new foot and direction are drawn, so all three
legs are trained.

r27: no pose pull, a lift counts from 1 cm, the hold pays only once the CoM is
within 2 cm of the stance line, the shift term has a linear far part.

Command vector (observed): one-hot foot (3) + direction unit vector in the
trunk's heading frame (2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

FEET = ("left", "right", "rear")      # contact sensor / sole site order
DIRS = ("ccw", "cw", "out")
# Directions per foot, heading frame (x forward, y left). "out": from the trunk
# centre toward the foot in the SPIDER stance (left sole ~(0.05, 0.10), rear
# ~(-0.11, 0)); "ccw" / "cw": the foot swung around the body, counter-clockwise /
# clockwise seen from above (out turned by +90 / -90 deg). r25-r26 used the
# robot's left / right, which sent the left foot "right" under the trunk.
_OUT = {"left": (0.45, 0.89), "right": (0.45, -0.89), "rear": (-1.0, 0.0)}


def direction_vector(foot: int, direction: int) -> tuple[float, float]:
  ox, oy = _OUT[FEET[foot]]
  if DIRS[direction] == "ccw":
    return (-oy, ox)
  if DIRS[direction] == "cw":
    return (oy, -ox)
  return (ox, oy)


class ReachCommand(CommandTerm):
  cfg: ReachCommandCfg

  def __init__(self, cfg: ReachCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.foot = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.direction = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.dir_b = torch.zeros(self.num_envs, 2, device=self.device)
    table = torch.tensor([[direction_vector(f, d) for d in range(3)] for f in range(3)])
    self._table = table.to(self.device)                                # [foot, dir, 2]
    self.metrics["hold_share"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["reach_cm"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    onehot = torch.nn.functional.one_hot(self.foot, 3).float()
    return torch.cat((onehot, self.dir_b), dim=1)

  def set(self, foot: int, direction: int, env_ids: torch.Tensor | slice = slice(None)) -> None:
    """Fixed command (evaluation)."""
    self.foot[env_ids] = foot
    self.direction[env_ids] = direction
    self.dir_b[env_ids] = self._table[foot, direction]

  def _update_metrics(self) -> None:
    pass  # filled by reach_cycle

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    self.foot[env_ids] = torch.randint(0, 3, (n,), device=self.device)
    self.direction[env_ids] = torch.randint(0, 3, (n,), device=self.device)
    self.dir_b[env_ids] = self._table[self.foot[env_ids], self.direction[env_ids]]

  def _update_command(self) -> None:
    pass


@dataclass(kw_only=True)
class ReachCommandCfg(CommandTermCfg):
  def build(self, env: ManagerBasedRlEnv) -> ReachCommand:
    return ReachCommand(self, env)


def _along(com: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  """Position of com's projection along a -> b, as a fraction (0 at a, 1 at b)."""
  ab = b - a
  return torch.sum((com - a) * ab, dim=1) / torch.sum(ab * ab, dim=1).clamp(min=1e-6)


def _signed_shift(com: torch.Tensor, a: torch.Tensor, b: torch.Tensor, lifted: torch.Tensor) -> torch.Tensor:
  """Signed horizontal distance of com from line a-b; positive away from `lifted`."""
  ab = b - a
  n = torch.stack((-ab[:, 1], ab[:, 0]), dim=1)
  n = n / torch.norm(n, dim=1, keepdim=True).clamp(min=1e-6)
  side = torch.sign(torch.sum((lifted - a) * n, dim=1))
  side = torch.where(side == 0, torch.ones_like(side), side)
  return -side * torch.sum((com - a) * n, dim=1)


class reach_cycle:
  """All reach rewards in one place (they share per-step state).

  Per step, with F the commanded foot and S the two others:
    shift  w_shift * band(s)       s = signed CoM distance from line S (m), plus
                                   how far the CoM's projection is outside the middle
                                   (mid_lo .. 1 - mid_lo) of the segment S; band scales
                                   with how far F is from line S (full at wide_full),
                                   band = 1 inside [0, band_hi], outside half a linear
                                   falloff (zero at `far`) and half an exp (std)
    hold   w_hold * (0.5 + 0.5 band(s))   while F is >= min_lift up, both S are down
                                   and the CoM is within `within` of the line; `within`
                                   ramps hold_within_start -> hold_within over
                                   hold_ramp_steps (env steps; r27 stalled 29 mm short
                                   with a fixed 20 mm and never lifted)
    reach  w_reach * clip(p/reach_air_max)   while F is up, p = progress of F along the
                                   commanded direction since lift-off
    land   w_land * clip(p, 0, land_max) / land_scale   when F lands after >= min_hold s up
                                   and >= min_lift high,
                                   then a new command is drawn; landing sooner pays w_early (0 since r26)
    wrong  w_wrong per foot in S that is up
    slip   w_slip * sum of squared sole speeds of S feet on the ground
  Logs each part as Metrics/reach_*.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    self.start = torch.zeros(env.num_envs, 2, device=env.device)
    self.air = torch.zeros(env.num_envs, device=env.device)
    self.peak = torch.zeros(env.num_envs, device=env.device)
    self.prev_up = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    self.prev_counter = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    self.others = torch.tensor([[1, 2], [0, 2], [0, 1]], device=env.device)

  def reset(self, env_ids=None):
    if env_ids is None:
      env_ids = slice(None)
    self.air[env_ids] = 0.0
    self.peak[env_ids] = 0.0
    self.prev_up[env_ids] = False

  def __call__(self, env: ManagerBasedRlEnv, sensor_name: str, command_name: str,
               asset_cfg: SceneEntityCfg,
               band_hi: float = 0.010, std: float = 0.010, far: float = 0.08,
               hold_within: float = 0.02, hold_within_start: float = 0.02,
               hold_ramp_steps: tuple[int, int] = (0, 1),
               min_lift: float = 0.010, min_hold: float = 1.0, mid_lo: float = 0.25,
               wide_full: float = 0.12,
               reach_air_max: float = 0.08, land_max: float = 0.12, land_scale: float = 0.05,
               w_shift: float = 1.0, w_hold: float = 2.0, w_reach: float = 1.0, w_land: float = 5.0,
               w_early: float = 0.0, w_wrong: float = -1.0, w_slip: float = -20.0) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    term: ReachCommand = env.command_manager.get_term(command_name)
    B = env.num_envs
    ar = torch.arange(B, device=env.device)
    f = term.foot
    # a new command: forget the swing state
    new_cmd = term.command_counter != self.prev_counter
    self.prev_counter = term.command_counter.clone()
    self.air = torch.where(new_cmd, torch.zeros_like(self.air), self.air)
    self.prev_up = torch.where(new_cmd, torch.zeros_like(self.prev_up), self.prev_up)

    down = sensor.data.found > 0                                       # [B, 3]
    soles = asset.data.site_pos_w[:, asset_cfg.site_ids, :2]           # [B, 3, 2]
    sv = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
    com = asset.data.data.subtree_com[:, asset.indexing.root_body_id, :2]
    o = self.others[f]                                                 # [B, 2]
    a, b = soles[ar, o[:, 0]], soles[ar, o[:, 1]]
    pf = soles[ar, f]
    s = _signed_shift(com, a, b, pf)
    # Over the middle of the two stance feet, not near one of them: r28 stood the
    # CoM on the rear foot, which lies on both the left-lift and the right-lift
    # lines, and so "shifted" for either command without moving.
    t = _along(com, a, b)
    seg = torch.norm(b - a, dim=1)
    off_mid = (torch.clamp(mid_lo - t, min=0.0) + torch.clamp(t - (1.0 - mid_lo), min=0.0)) * seg
    out = torch.clamp(-s, min=0.0) + torch.clamp(s - band_hi, min=0.0) + off_mid
    # The lifted foot must stay well off the stance line (a wide tripod): r29
    # drew both main feet together, so the two main-foot lines nearly coincided
    # and one CoM spot served both commands. SPIDER puts each foot ~17 cm off.
    ab_n = torch.stack((-(b - a)[:, 1], (b - a)[:, 0]), dim=1) / seg.clamp(min=1e-6)[:, None]
    lift_off_line = torch.abs(torch.sum((pf - a) * ab_n, dim=1))
    wide = (lift_off_line / wide_full).clamp(0.0, 1.0)
    # linear far part + fine part: the SPIDER stance starts 5-6 cm short of the
    # line, where an exp term is flat (r25-r26 shifted only 1-3 cm)
    band = wide * (0.5 * (1.0 - out / far).clamp(0.0, 1.0) + 0.5 * torch.exp(-torch.square(out) / std**2))

    heights = env.scene["foot_height_scan"].data.heights               # [B, 3]
    f_up = ~down[ar, f]
    f_high = f_up & (heights[ar, f] >= min_lift)
    s_down = down[ar, o[:, 0]] & down[ar, o[:, 1]]
    s_up_count = (~down[ar, o[:, 0]]).float() + (~down[ar, o[:, 1]]).float()

    # direction in the world frame
    yaw = asset.data.heading_w
    c, sn = torch.cos(yaw), torch.sin(yaw)
    d = torch.stack((c * term.dir_b[:, 0] - sn * term.dir_b[:, 1],
                     sn * term.dir_b[:, 0] + c * term.dir_b[:, 1]), dim=1)
    lifted_now = f_up & ~self.prev_up
    self.start = torch.where(lifted_now[:, None], pf, self.start)
    self.air = torch.where(f_up, self.air + env.step_dt, self.air)
    p = torch.sum((pf - self.start) * d, dim=1)

    shift = w_shift * band * s_down.float()
    # the foot >= 1 cm up, both stance feet down, CoM within hold_within of the
    # line (r26 lifted the right foot 7-8 cm short of it, by tipping)
    r0, r1 = hold_ramp_steps
    k = min(1.0, max(0.0, (env.common_step_counter - r0) / max(1, r1 - r0)))
    within = hold_within_start + k * (hold_within - hold_within_start)
    hold_ok = f_high & s_down & (out <= within) & (lift_off_line >= 0.5 * wide_full)
    hold = w_hold * (0.5 + 0.5 * band) * hold_ok.float()
    self.peak = torch.where(f_up, torch.maximum(self.peak, heights[ar, f]), self.peak)
    reach = w_reach * (p / reach_air_max).clamp(0.0, 1.0) * f_up.float()
    landed = ~f_up & self.prev_up
    ok = landed & (self.air >= min_hold) & (self.peak >= min_lift)
    land = w_land * (p.clamp(0.0, land_max) / land_scale) * ok.float()
    early = w_early * (landed & ~ok).float()
    wrong = w_wrong * s_up_count
    s_slip = torch.square(sv[ar, o[:, 0]]).sum(-1) * down[ar, o[:, 0]] + \
             torch.square(sv[ar, o[:, 1]]).sum(-1) * down[ar, o[:, 1]]
    slip = w_slip * s_slip

    # after a landing (good or early) draw a new foot and direction next step
    term.time_left = torch.where(landed, torch.zeros_like(term.time_left), term.time_left)
    term.metrics["hold_share"] += hold_ok.float() / (6.0 / env.step_dt)
    term.metrics["reach_cm"] = torch.where(ok, 100.0 * p, term.metrics["reach_cm"])
    self.air = torch.where(landed, torch.zeros_like(self.air), self.air)
    self.peak = torch.where(landed | new_cmd, torch.zeros_like(self.peak), self.peak)
    self.prev_up = f_up

    log = env.extras.setdefault("log", {})
    for k, v in (("shift", shift), ("hold", hold), ("reach", reach), ("land", land),
                 ("early", early), ("wrong", wrong), ("slip", slip)):
      log[f"Metrics/reach_{k}"] = v.mean()
    log["Metrics/reach_shift_mm"] = 1000.0 * s.mean()
    log["Metrics/reach_off_mid_mm"] = 1000.0 * off_mid.mean()
    log["Metrics/reach_lift_off_line_mm"] = 1000.0 * lift_off_line.mean()
    log["Metrics/reach_hold_within_mm"] = torch.tensor(1000.0 * within)
    return shift + hold + reach + land + early + wrong + slip
