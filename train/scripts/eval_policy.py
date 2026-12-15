"""Measure what a checkpoint actually does for a set of velocity commands.

Runs N robots (randomised friction/CoM as in training, no pushes) through each
scenario, measures body-frame velocity and yaw rate over the settled part of
the scenario, and draws the top-down paths. Numbers, not a video.

    uv run python scripts/eval_policy.py --checkpoint PATH [--envs 16]

Writes <run>/eval/<checkpoint>.md and <checkpoint>_paths.png; with --video also
one mp4 per scenario (robot 0) in <run>/eval/<checkpoint>_videos/.
"""

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio
import matplotlib.pyplot as plt
import torch

import mjlab_tripod.tasks  # noqa: F401  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Crawl-Flat-Tripod"
# name, seconds, vx, vy, yaw rate
SCENARIOS = [
  ("forward 0.12", 6, 0.12, 0.0, 0.0),
  ("forward 0.20", 6, 0.20, 0.0, 0.0),
  ("forward 0.30", 6, 0.30, 0.0, 0.0),
  ("forward 0.35", 6, 0.35, 0.0, 0.0),
  ("forward 0.50", 6, 0.50, 0.0, 0.0),
  ("forward 0.60", 6, 0.60, 0.0, 0.0),
  ("forward 0.80", 6, 0.80, 0.0, 0.0),
  ("forward 1.00", 6, 1.00, 0.0, 0.0),
  ("backward 0.08", 6, -0.08, 0.0, 0.0),
  ("sideways 0.05", 6, 0.0, 0.05, 0.0),
  ("turn left 0.5", 6, 0.0, 0.0, 0.5),
  ("turn right 0.5", 6, 0.0, 0.0, -0.5),
  ("arc 0.10 + 0.4", 8, 0.10, 0.0, 0.4),
  ("stand", 4, 0.0, 0.0, 0.0),
]
SETTLE = 1.5  # s ignored at the start of each scenario


def yaw_of(q: torch.Tensor) -> torch.Tensor:
  w, x, y, z = q.unbind(-1)
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", default=TASK)
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--envs", type=int, default=16)
  ap.add_argument("--video", action="store_true", help="also write one mp4 per scenario")
  ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  ap.add_argument("--only", nargs="+", default=None, help="run only scenarios with these names")
  args = ap.parse_args()

  agent_cfg = load_rl_cfg(args.task)
  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = args.envs
  tw = env_cfg.commands["twist"]
  tw.resampling_time_range = (1e9, 1e9)
  tw.heading_command = False
  tw.ranges.heading = None
  tw.rel_standing_envs = 0.0
  tw.rel_heading_envs = 0.0
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device,
                          render_mode="rgb_array" if args.video else None)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(args.task)(venv, asdict(agent_cfg), device=args.device)
  runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)
  robot = env.scene["robot"]
  twist = env.command_manager.get_term("twist")
  dt = env.step_dt

  rows, paths = [], {}
  vid_dir = args.checkpoint.parent / "eval" / f"{args.checkpoint.stem}_videos"
  if args.video:
    vid_dir.mkdir(parents=True, exist_ok=True)
  for name, seconds, vx, vy, wz in SCENARIOS:
    if args.only and name not in args.only:
      continue
    obs, _ = venv.reset()
    cmd = torch.tensor([vx, vy, wz], device=args.device)
    steps = int(seconds / dt)
    settle = int(SETTLE / dt)
    vel_sum = torch.zeros(args.envs, 3, device=args.device)
    n = 0
    tilt_sum = torch.zeros(args.envs, device=args.device)    # deg
    rate_sq = torch.zeros(args.envs, device=args.device)     # (rad/s)^2, roll/pitch
    acc_sq = torch.zeros(args.envs, device=args.device)      # (rad/s^2)^2, roll/pitch
    prev_w = robot.data.root_link_ang_vel_b[:, :2].clone()
    falls = torch.zeros(args.envs, dtype=torch.bool, device=args.device)
    start = robot.data.root_link_pos_w[:, :2].clone()
    yaw0 = yaw_of(robot.data.root_link_quat_w)
    xy = []
    frames = []
    for k in range(steps):
      twist.vel_command_b[:] = cmd
      with torch.no_grad():
        obs, _, dones, *_ = venv.step(policy(obs))
      falls |= dones.bool() & (env.episode_length_buf > 0)
      d = robot.data.root_link_pos_w[:, :2] - start  # into each robot's start heading
      c0, s0 = torch.cos(yaw0), torch.sin(yaw0)
      xy.append(torch.stack((c0 * d[:, 0] + s0 * d[:, 1], -s0 * d[:, 0] + c0 * d[:, 1]), dim=1).cpu())
      if args.video:
        frames.append(env.render())
      if k >= settle:
        v = robot.data.root_link_lin_vel_b
        vel_sum += torch.stack((v[:, 0], v[:, 1], robot.data.root_link_ang_vel_b[:, 2]), dim=1)
        g = robot.data.projected_gravity_b
        tilt_sum += torch.rad2deg(torch.asin(torch.norm(g[:, :2], dim=1).clamp(max=1.0)))
        w = robot.data.root_link_ang_vel_b[:, :2]
        rate_sq += torch.sum(w * w, dim=1)
        acc_sq += torch.sum(((w - prev_w) / dt) ** 2, dim=1)
        n += 1
      prev_w = robot.data.root_link_ang_vel_b[:, :2].clone()
    mean = (vel_sum / n).cpu()
    dyaw = torch.rad2deg(torch.remainder(yaw_of(robot.data.root_link_quat_w) - yaw0 + math.pi,
                                         2 * math.pi) - math.pi).cpu()
    body = ((tilt_sum / n).mean().item(), (rate_sq / n).sqrt().mean().item(), (acc_sq / n).sqrt().mean().item())
    rows.append((name, (vx, vy, wz), mean.mean(0), mean.std(0), dyaw.mean().item(), int(falls.sum()), body))
    paths[name] = torch.stack(xy)  # [T, envs, 2]
    if args.video:
      slug = name.replace(" ", "_").replace("+", "and")
      imageio.mimwrite(vid_dir / f"{len(paths)}_{slug}.mp4", frames, fps=round(1 / dt), macro_block_size=1)

  out_dir = args.checkpoint.parent / "eval"
  out_dir.mkdir(exist_ok=True)
  stem = args.checkpoint.stem
  lines = [f"# Eval {args.checkpoint.parent.name}/{stem}", "",
           f"{args.envs} robots per scenario, averages after the first {SETTLE} s.", "",
           "Body: mean tilt, RMS roll/pitch rate, RMS roll/pitch angular acceleration (jerkiness).", "",
           "| scenario | cmd vx, vy, wz | measured vx | vy | wz | achieved | heading change (deg) | tilt (deg) | rate (rad/s) | ang acc (rad/s^2) | falls |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
  for name, c, m, s, dyaw, f, body in rows:
    main_axis = 2 if c[2] != 0 and c[0] == 0 else (0 if c[0] != 0 else 1)
    ach = f"{100 * m[main_axis] / c[main_axis]:.0f}%" if c[main_axis] != 0 else "-"
    lines.append(f"| {name} | {c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f} | {m[0]:.3f} ± {s[0]:.3f} | "
                 f"{m[1]:.3f} | {m[2]:.2f} ± {s[2]:.2f} | {ach} | {dyaw:.0f} | {body[0]:.1f} | {body[1]:.2f} | "
                 f"{body[2]:.1f} | {f}/{args.envs} |")
  report = out_dir / f"{stem}.md"
  report.write_text("\n".join(lines) + "\n")
  print("\n".join(lines))

  fig, axes = plt.subplots(2, 4, figsize=(16, 8))
  for ax, (name, xy) in zip(axes.flat, paths.items()):
    for e in range(xy.shape[1]):
      ax.plot(xy[:, e, 0], xy[:, e, 1], lw=0.8, alpha=0.6)
    ax.plot(0, 0, "ko", ms=4)
    ax.set_title(name)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("forward at start (m)")
    ax.set_ylabel("left at start (m)")
  fig.suptitle(f"{args.checkpoint.parent.name}/{stem}: base paths, top view (start at origin)")
  fig.tight_layout()
  png = out_dir / f"{stem}_paths.png"
  fig.savefig(png, dpi=90)
  print(f"\nreport {report}\npaths  {png}")


if __name__ == "__main__":
  main()
