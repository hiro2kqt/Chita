"""How well does an imitation checkpoint follow the key-pose reference?

Every robot runs one (foot, direction) reference from start to end; all valid
pairs in parallel. Measured: mean joint error to the reference (rad), share of
steps whose foot contacts match it, share of the "foot up" steps with the
named foot really >= 1 cm up, falls.

    TRIPOD_MODEL=.../t_foot/robot.xml uv run python scripts/eval_imitate.py --checkpoint PATH [--robots 8] [--video-only]

Writes <run>/eval/<ckpt>_imitate.md; --video-only: one robot through every pair,
camera on the side of the named foot: <ckpt>_imitate_tour.mp4.
"""

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import imageio
import numpy as np
import torch

import mjlab_tripod.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab_tripod.tasks.imitate import DIRS, FEET, SEGMENTS
from mjlab_tripod.tasks.reach import _OUT

TASK = "Mjlab-Imitate-Reach-Flat-Tripod"


def segment_at(t, dt):
  s = 0.0
  for name, secs, _ in SEGMENTS:
    s += secs
    if t * dt < s:
      return name
  return SEGMENTS[-1][0]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", default=TASK)
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--robots", type=int, default=8)
  ap.add_argument("--video-only", action="store_true")
  ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = ap.parse_args()
  agent_cfg = load_rl_cfg(args.task)
  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.commands["imitate"].resampling_time_range = (1e9, 1e9)
  probe_cfg = None
  if args.video_only:
    env_cfg.scene.num_envs = 1
    env_cfg.viewer.width, env_cfg.viewer.height = 960, 640
  env0 = None
  # build once to learn the valid pairs
  env_cfg.scene.num_envs = 1 if args.video_only else 9 * args.robots
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode="rgb_array" if args.video_only else None)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(args.task)(venv, asdict(agent_cfg), device=args.device)
  runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)
  term = env.command_manager.get_term("imitate")
  pairs = [tuple(p) for p in term.valid.nonzero().tolist()]
  out_dir = args.checkpoint.parent / "eval"
  out_dir.mkdir(exist_ok=True)
  stem = args.checkpoint.stem
  robot = env.scene["robot"]
  sensor = env.scene["feet_ground_contact"]
  heights = env.scene["foot_height_scan"]
  n = env.num_envs
  dev = args.device

  if args.video_only:
    from PIL import Image, ImageDraw
    frames = []
    for f, d in pairs:
      obs, _ = venv.reset()
      term.set(f, d)
      ox, oy = _OUT[FEET[f]]
      for k in range(term.T):
        az = math.degrees(math.atan2(oy, ox)) + 180.0 + math.degrees(robot.data.heading_w[0].item())
        env._offline_renderer._cam.azimuth = az
        with torch.no_grad():
          obs, *_ = venv.step(policy(obs))
        term.set(f, d, t=k + 1)
        q = robot.data.joint_pos[0, term.actuated]
        err = (q - term.ref_q()[0, term.actuated]).abs().mean().item()
        up = sensor.data.found[0, f].item() == 0
        im = Image.fromarray(env.render())
        dr = ImageDraw.Draw(im)
        dr.rectangle((0, 0, im.width, 46), fill=(0, 0, 0))
        dr.multiline_text((8, 5), f"lift {FEET[f]} foot, reach {DIRS[d]}   phase: {segment_at(k, env.step_dt)}\n"
                          f"joint error {err:.2f} rad   reference foot {'UP' if term.ref_up()[0] else 'down'}, "
                          f"actual {'UP' if up else 'down'} ({100 * heights.data.heights[0, f].item():.1f} cm)",
                          fill=(255, 255, 255), spacing=5, font_size=15)
        frames.append(np.asarray(im))
    mp4 = out_dir / f"{stem}_imitate_tour.mp4"
    imageio.mimwrite(mp4, frames, fps=round(1 / env.step_dt), macro_block_size=1)
    print(f"video {mp4}")
    return

  idx = torch.arange(n, device=dev) // args.robots
  use = idx < len(pairs)
  obs, _ = venv.reset()
  for c, (f, d) in enumerate(pairs):
    term.set(f, d, (idx == c).nonzero().flatten())
  err = torch.zeros(n, device=dev); match = torch.zeros(n, device=dev)
  upw = torch.zeros(n, device=dev); upok = torch.zeros(n, device=dev)
  fell = torch.zeros(n, dtype=torch.bool, device=dev)
  ar = torch.arange(n, device=dev)
  for k in range(term.T):
    with torch.no_grad():
      obs, _, dones, *_ = venv.step(policy(obs))
    fell |= dones.bool()
    for c, (f, d) in enumerate(pairs):
      term.set(f, d, (idx == c).nonzero().flatten(), t=k + 1)
    q = robot.data.joint_pos[:, term.actuated]
    err += (q - term.ref_q()[:, term.actuated]).abs().mean(dim=1)
    down = sensor.data.found > 0
    want_down = torch.ones_like(down)
    want_down[ar, term.foot] = ~term.ref_up()
    match += (down == want_down).all(dim=1).float()
    ru = term.ref_up().float()
    upw += ru
    upok += ru * ((~down[ar, term.foot]) & (heights.data.heights[ar, term.foot] >= 0.01)).float()
  lines = [f"# Imitation eval {args.checkpoint.parent.name}/{stem}", "",
           f"{args.robots} robots per pair, one full reference ({term.duration:.1f} s); fallen robots excluded.", "",
           "| foot | direction | joint error (rad) | contacts match | foot up when it should be | falls |",
           "|---|---|---|---|---|---|"]
  for c, (f, d) in enumerate(pairs):
    sel = (idx == c) & ~fell
    nf = int(((idx == c) & fell).sum())
    if sel.sum() == 0:
      lines.append(f"| {FEET[f]} | {DIRS[d]} | - | - | - | {nf} |")
      continue
    lines.append(f"| {FEET[f]} | {DIRS[d]} | {(err[sel] / term.T).mean():.3f} | {100 * (match[sel] / term.T).mean():.0f}% | "
                 f"{100 * (upok[sel] / upw[sel].clamp(min=1)).mean():.0f}% | {nf} |")
  (out_dir / f"{stem}_imitate.md").write_text("\n".join(lines) + "\n")
  print("\n".join(lines))


if __name__ == "__main__":
  main()
