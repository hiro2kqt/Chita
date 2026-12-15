"""How well does a fall-recovery checkpoint (Mjlab-Recover-Flat-Tripod) get back to three legs?

N robots start each 6 s episode from a random fall (any orientation, random joints, tumbling;
see tasks/recover_env_cfg.py), for several episodes. A robot counts as recovered when it is upright
(tilt < 20 deg), all three feet are down and the trunk is within 2 cm of the SPIDER height; it
'holds' if it is still recovered over the last 1 s. Results are split by how the robot lay once the
fall settled (tilt at 0.5 s): upright-ish (< 45 deg), on its side (45-135), on its back (> 135).
With --video, one robot is filmed for --video episodes from a fixed camera.

    TRIPOD_MODEL=... uv run python scripts/eval_recover.py --checkpoint RUN/model_N.pt [--robots 64] [--episodes 4] [--video 8]

Writes RUN/eval/<ckpt>_recover.md (and <ckpt>_recover.mp4).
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
from mjlab_tripod.tasks.recover_env_cfg import SPIDER_HEIGHT, hold_action, recovered

TASK = "Mjlab-Recover-Flat-Tripod"
SETTLE_S = 0.5
HOLD_S = 1.0
CLASSES = (("upright-ish (< 45 deg)", 0, 45), ("on its side (45-135 deg)", 45, 135), ("on its back (> 135 deg)", 135, 181))


def run(args, video_eps):
  agent_cfg = load_rl_cfg(args.task)
  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = 1 if video_eps else args.robots
  T = int(round(env_cfg.episode_length_s / (env_cfg.decimation * env_cfg.sim.mujoco.timestep)))
  env_cfg.episode_length_s += args.pre  # the held fall comes on top of the policy's time
  if video_eps:
    env_cfg.viewer.width, env_cfg.viewer.height = 640, 480
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode="rgb_array" if video_eps else None)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(args.task)(venv, asdict(agent_cfg), device=args.device)
  runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)
  robot = env.scene["robot"]
  dt, n, dev = env.step_dt, env.num_envs, args.device
  pre_k = int(round(args.pre / dt))
  settle_k, hold_k = int(SETTLE_S / dt), int(HOLD_S / dt)
  rows, frames = [], []
  for ep in range(video_eps or args.episodes):
    obs, _ = venv.reset()
    if pre_k:  # fall and lie still with the joints held, policy off; then start as in training
      hold = hold_action(env).clone()
      for _ in range(pre_k):
        env.step(hold)
        if video_eps:
          cam = env._offline_renderer._cam
          cam.azimuth, cam.elevation, cam.distance = 120.0, -25.0, 0.7
          frames.append(env.render())
      env.action_manager.reset()
      obs = venv.get_observations()
    tilt0 = torch.zeros(n, device=dev)
    first = torch.full((n,), float("nan"), device=dev)
    held = torch.zeros(n, device=dev)  # steps recovered in the last HOLD_S
    miss = torch.zeros(3, device=dev)
    qv_all, air, jit = [], torch.zeros(n, device=dev), torch.zeros(n, device=dev)  # last HOLD_S: steps tilted / foot up / height off
    rec_end = torch.zeros(n, dtype=torch.bool, device=dev)
    for k in range(T - 2):  # stop before the time-out resets the robots
      with torch.no_grad():
        obs, *_ = venv.step(policy(obs))
      g = robot.data.projected_gravity_b
      tilt = torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1)))
      if k == 0:  # pose at release, before the policy acts
        tilt0 = tilt.clone()
      r = recovered(env, "feet_ground_contact") > 0
      first = torch.where(torch.isnan(first) & r, torch.full_like(first, k * dt), first)
      if k >= T - 2 - hold_k:
        held += r.float()
        f = env.scene["feet_ground_contact"].data.found > 0
        z = robot.data.root_link_pos_w[:, 2]
        miss += torch.stack([(tilt > 20).float().mean(), (~f.all(1)).float().mean(),
                             ((z - SPIDER_HEIGHT).abs() >= 0.02).float().mean()]) / hold_k
      rec_end = r
      qv_all.append(robot.data.joint_vel.abs().max(dim=1).values)
      fnd = env.scene["feet_ground_contact"].data.found > 0
      vz = robot.data.root_link_lin_vel_w[:, 2]
      if "robot_ground_touch" in env.scene.sensors:  # true flight: no part of the robot on the ground
        off = env.scene["robot_ground_touch"].data.found[:, 0] == 0
      else:  # older tasks: all feet off and rising (also counts rolling over on the back)
        off = (~fnd.any(1)) & (vz > 0.05)
      air += (off & (k * dt > 0.3)).float()
      if k >= T - 2 - hold_k:
        jit += robot.data.joint_vel.square().mean(1)
      if video_eps:
        cam = env._offline_renderer._cam
        cam.azimuth, cam.elevation, cam.distance = 120.0, -25.0, 0.7
        frames.append(env.render())
    qa = torch.stack(qv_all)
    print(f"ep {ep}: peak joint speed p50/p99 over robots {qa.max(0).values.median():.1f} / "
          f"{qa.max(0).values.quantile(0.99):.1f} rad/s (servo no-load 11.9); robots that hop (>= 2 steps airborne & rising "
          f"after 0.3 s): {100 * (air >= 2).float().mean():.0f} %; joint speed RMS last 1 s {(jit / hold_k).sqrt().median():.2f} rad/s")
    rows.append((tilt0.cpu(), first.cpu(), (held / hold_k >= 0.9).cpu(), rec_end.cpu(),
                 qa.max(0).values.cpu(), (air >= 2).cpu(), (jit / hold_k).sqrt().cpu()))
    print(f"ep {ep}: last {HOLD_S} s, share of robot-steps tilted / foot up / height off: "
          f"{', '.join(f'{100 * x:.0f} %' for x in miss.tolist())}")
  env.close()
  return rows, frames, dt


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", default=TASK)
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--robots", type=int, default=64)
  ap.add_argument("--episodes", type=int, default=4)
  ap.add_argument("--video", type=int, default=0, help="film one robot for this many episodes")
  ap.add_argument("--pre", type=float, default=0.0,
                  help="seconds of fall + lying still (joints held, policy off) before the policy starts")
  ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = ap.parse_args()
  out_dir = args.checkpoint.parent / "eval"
  out_dir.mkdir(parents=True, exist_ok=True)
  if args.video:
    _, frames, dt = run(args, args.video)
    mp4 = out_dir / f"{args.checkpoint.stem}_recover{'_pre' if args.pre else ''}.mp4"
    imageio.mimwrite(mp4, frames, fps=round(1 / dt), macro_block_size=1)
    print(mp4)
    return
  rows, _, _ = run(args, 0)
  tilt0, first, held, rec_end, qpk, hops, jit = (torch.cat([r[i] for r in rows]) for i in range(7))
  N = len(tilt0)
  lines = [f"# Recovery eval {args.checkpoint.parent.name}/{args.checkpoint.stem}", "",
           f"Task {args.task}, {args.robots} robots x {args.episodes} episodes = {N} starts. Recovered = tilt < 20 deg,",
           "three feet down, trunk within 2 cm of the SPIDER height. Held = recovered for at least 90 % of the last 1 s.",
           "Start class = tilt at release (before the policy acts).", "",
           "Motion: peak joint speed per robot (servo no-load 11.9 rad/s); hop = >= 2 steps with the whole robot off the ground;",
           "jitter = joint speed RMS over the last 1 s.", "",
           "| start | falls | recovered at the end | held (>= 90 % of last 1 s) | time to recover, median (p90) | peak joint speed median (p90) | hops | jitter median |",
           "|---|---|---|---|---|---|---|---|"]

  def row(name, m):
    c = int(m.sum())
    if c == 0:
      return f"| {name} | 0 | - | - | - | - | - | - |"
    t = first[m & ~torch.isnan(first)]
    ts = f"{t.median():.2f} s ({t.quantile(0.9):.2f} s)" if len(t) else "-"
    return (f"| {name} | {c} | {100 * rec_end[m].float().mean():.0f} % | {100 * held[m].float().mean():.0f} % | {ts} | "
            f"{qpk[m].median():.1f} ({qpk[m].quantile(0.9):.1f}) rad/s | {100 * hops[m].float().mean():.0f} % | {jit[m].median():.2f} rad/s |")

  for name, lo, hi in CLASSES:
    lines.append(row(name, (tilt0 >= lo) & (tilt0 < hi)))
  lines.append(row("**all**", torch.ones(N, dtype=torch.bool)))
  tag = args.task.removeprefix("Mjlab-").removesuffix("-Flat-Tripod")
  md = out_dir / f"{args.checkpoint.stem}_recover{'_' + tag if args.task != TASK else ''}{'_pre' if args.pre else ''}.md"
  md.write_text("\n".join(lines) + "\n")
  print("\n".join(lines))


if __name__ == "__main__":
  main()
