"""How well does a reach checkpoint balance on two feet and reach out the third?

Every robot holds one (foot, direction) command; all 9 combinations run in
parallel. Measured over the run: share of time with the named foot up and the
other two down, signed hip shift (CoM past the line of the two stance feet, mm,
positive = toward the stance side), landings after >= 1 s up and how far they
reached along the commanded direction, falls.

    uv run python scripts/eval_reach.py --checkpoint PATH [--robots 8] [--video | --video-only]

Writes <run>/eval/<ckpt>_reach.md; --video a 45 s tour (robot 0, 9 commands x 5 s)
with the command and measurements on each frame: <ckpt>_reach_tour.mp4.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import imageio
import numpy as np
import torch

import mjlab_tripod.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab_tripod.robot import SOLE_SITES
from mjlab_tripod.tasks.reach import DIRS, FEET, _along, _signed_shift

TASK = "Mjlab-Reach-Flat-Tripod"
COMBOS = [(f, d) for f in range(3) for d in range(3)]
SECONDS = 10.0
MIN_HOLD = 1.0
OTHERS = [[1, 2], [0, 2], [0, 1]]


class Probe:
  """Per-env measurements of the reach state (mirrors reach_cycle)."""

  def __init__(self, env, n, dev):
    self.robot = env.scene["robot"]
    self.sensor = env.scene["feet_ground_contact"]
    self.heights = env.scene["foot_height_scan"]
    self.term = env.command_manager.get_term("reach")
    self.sites = [self.robot.site_names.index(s) for s in SOLE_SITES]
    self.others = torch.tensor(OTHERS, device=dev)
    self.dt = env.step_dt
    self.prev_up = torch.zeros(n, dtype=torch.bool, device=dev)
    self.air = torch.zeros(n, device=dev)
    self.start = torch.zeros(n, 2, device=dev)
    self.last_reach = torch.full((n,), float("nan"), device=dev)

  def step(self):
    r, t = self.robot, self.term
    n = r.data.root_link_pos_w.shape[0]
    ar = torch.arange(n, device=self.air.device)
    down = self.sensor.data.found > 0
    soles = r.data.site_pos_w[:, self.sites, :2]
    com = r.data.data.subtree_com[:, r.indexing.root_body_id, :2]
    f = t.foot
    o = self.others[f]
    a, b, pf = soles[ar, o[:, 0]], soles[ar, o[:, 1]], soles[ar, f]
    shift = _signed_shift(com, a, b, pf)
    along = _along(com, a, b)
    f_up = ~down[ar, f]
    high = self.heights.data.heights[ar, f] >= 0.010
    s_down = down[ar, o[:, 0]] & down[ar, o[:, 1]]
    yaw = r.data.heading_w
    c, sn = torch.cos(yaw), torch.sin(yaw)
    d = torch.stack((c * t.dir_b[:, 0] - sn * t.dir_b[:, 1], sn * t.dir_b[:, 0] + c * t.dir_b[:, 1]), dim=1)
    self.start = torch.where((f_up & ~self.prev_up)[:, None], pf, self.start)
    self.air = torch.where(f_up, self.air + self.dt, self.air)
    p = torch.sum((pf - self.start) * d, dim=1)
    landed = ~f_up & self.prev_up
    ok = landed & (self.air >= MIN_HOLD)
    self.last_reach = torch.where(ok, p, self.last_reach)
    air_now = self.air.clone()
    self.air = torch.where(landed, torch.zeros_like(self.air), self.air)
    self.prev_up = f_up
    return dict(shift=shift, along=along, hold=f_up & high & s_down, landed_ok=ok, reach=p, air=air_now, f_up=f_up)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", default=TASK)
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--robots", type=int, default=8)
  ap.add_argument("--video", action="store_true")
  ap.add_argument("--video-only", action="store_true")
  ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = ap.parse_args()
  args.video |= args.video_only
  n = 1 if args.video_only else len(COMBOS) * args.robots
  agent_cfg = load_rl_cfg(args.task)
  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = n
  env_cfg.commands["reach"].resampling_time_range = (1e9, 1e9)
  if args.video:
    env_cfg.viewer.width, env_cfg.viewer.height = 960, 640
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode="rgb_array" if args.video else None)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(args.task)(venv, asdict(agent_cfg), device=args.device)
  runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)
  term = env.command_manager.get_term("reach")
  out_dir = args.checkpoint.parent / "eval"
  out_dir.mkdir(exist_ok=True)
  stem = args.checkpoint.stem
  dev = args.device

  if args.video_only:
    record_tour(env, venv, policy, term, dev, out_dir / f"{stem}_reach_tour.mp4")
    return

  idx = torch.arange(n, device=dev) // args.robots
  foot = torch.tensor([COMBOS[i][0] for i in idx.tolist()], device=dev)
  dirn = torch.tensor([COMBOS[i][1] for i in idx.tolist()], device=dev)

  def apply():
    for c, (f, d) in enumerate(COMBOS):
      term.set(f, d, (idx == c).nonzero().flatten())

  obs, _ = venv.reset()
  probe = Probe(env, n, dev)
  hold = torch.zeros(n, device=dev)
  shift_hold = torch.zeros(n, device=dev)
  shift_all = torch.zeros(n, device=dev)
  lands = torch.zeros(n, device=dev)
  reach_sum = torch.zeros(n, device=dev)
  best = torch.zeros(n, device=dev)
  fell = torch.zeros(n, dtype=torch.bool, device=dev)
  steps = int(SECONDS / env.step_dt)
  for _ in range(steps):
    apply()
    with torch.no_grad():
      obs, _, dones, *_ = venv.step(policy(obs))
    fell |= dones.bool()
    apply()  # a landing triggers a resample inside the step: restore the command
    m = probe.step()
    hold += m["hold"].float()
    shift_hold += m["shift"] * m["hold"].float()
    shift_all += m["shift"]
    lands += m["landed_ok"].float()
    reach_sum += torch.where(m["landed_ok"], m["reach"], torch.zeros_like(m["reach"]))
    best = torch.where(m["landed_ok"], torch.maximum(best, m["reach"]), best)

  lines = [f"# Reach eval {args.checkpoint.parent.name}/{stem}", "",
           f"{args.robots} robots per command, {SECONDS:.0f} s each; fallen robots excluded.",
           "hold: share of time with the named foot >= 1 cm up and the other two down. shift: CoM past the "
           "line of the two stance feet (mm, + = toward the stance side; target 0..10), mean over "
           "the hold / over the whole run. landings: per robot, after >= 1 s up. reach: along the "
           "commanded direction at those landings (cm), mean / best.", "",
           "| foot | direction | hold | shift hold / all (mm) | landings | reach mean / best (cm) | falls |",
           "|---|---|---|---|---|---|---|"]
  for c, (f, d) in enumerate(COMBOS):
    sel = (idx == c) & ~fell
    nf = int(((idx == c) & fell).sum())
    if sel.sum() == 0:
      lines.append(f"| {FEET[f]} | {DIRS[d]} | - | - | - | - | {nf} |")
      continue
    h = hold[sel].sum() / (sel.sum() * steps)
    sh = 1000 * shift_hold[sel].sum() / hold[sel].sum().clamp(min=1)
    sa = 1000 * shift_all[sel].sum() / (sel.sum() * steps)
    ln = lands[sel].mean()
    rm = 100 * reach_sum[sel].sum() / lands[sel].sum().clamp(min=1)
    rb = 100 * best[sel].max()
    lines.append(f"| {FEET[f]} | {DIRS[d]} | {100 * h:.0f}% | {sh:+.0f} / {sa:+.0f} | {ln:.1f} | "
                 f"{rm:.1f} / {rb:.1f} | {nf} |")
  report = out_dir / f"{stem}_reach.md"
  report.write_text("\n".join(lines) + "\n")
  print("\n".join(lines))
  print(f"\nreport {report}")
  if args.video:
    record_tour(env, venv, policy, term, dev, out_dir / f"{stem}_reach_tour.mp4")


def record_tour(env, venv, policy, term, dev, mp4, seconds=5.0):
  """Robot 0 through all 9 commands, with the command and measurements on each frame."""
  from PIL import Image, ImageDraw
  obs, _ = venv.reset()
  probe = Probe(env, env.num_envs, dev)
  frames, t_now = [], 0.0
  total = seconds * len(COMBOS)
  import math
  from mjlab_tripod.tasks.reach import _OUT
  for f, d in COMBOS:
    # look at the named foot from outside it: camera on that side of the robot
    ox, oy = _OUT[FEET[f]]
    az = math.degrees(math.atan2(oy, ox)) + 180.0 + math.degrees(env.scene["robot"].data.heading_w[0].item())
    if getattr(env, "_offline_renderer", None) is not None:
      env._offline_renderer._cam.azimuth = az
    for _ in range(int(seconds / env.step_dt)):
      term.set(f, d)
      with torch.no_grad():
        obs, *_ = venv.step(policy(obs))
      term.set(f, d)  # a landing triggers a resample inside the step
      m = probe.step()
      t_now += env.step_dt
      im = Image.fromarray(env.render())
      dr = ImageDraw.Draw(im)
      lr = probe.last_reach[0].item()
      text = (f"command: lift {FEET[f]} foot, reach {DIRS[d]}\n"
              f"hip shift {1000 * m['shift'][0].item():+5.0f} mm (target 0..10), "
              f"along {m['along'][0].item():.2f} (target 0.25..0.75)   "
              f"foot {'UP' if m['f_up'][0] else 'down'} {m['air'][0].item():4.1f} s   "
              f"last reach {'-' if lr != lr else f'{100 * lr:.1f} cm'}\n"
              f"t {t_now:5.1f} / {total:.0f} s")
      dr.rectangle((0, 0, im.width, 64), fill=(0, 0, 0))
      dr.multiline_text((8, 6), text, fill=(255, 255, 255), spacing=6, font_size=15)
      frames.append(np.asarray(im))
  imageio.mimwrite(mp4, frames, fps=round(1 / env.step_dt), macro_block_size=1)
  print(f"video  {mp4}")


if __name__ == "__main__":
  main()
