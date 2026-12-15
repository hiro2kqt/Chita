"""Film one robot from a chosen camera angle and report how much the tail joints move.

  uv run python scripts/render_side.py --task T --checkpoint RUN/model.pt [--seconds 8 --azimuth 90]

Writes RUN/eval/<ckpt>_side<az>.mp4 and prints, per tail joint, the range and RMS speed after --after s.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import imageio
import torch

import mjlab_tripod.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", required=True)
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--seconds", type=float, default=8.0)
  ap.add_argument("--after", type=float, default=3.0)
  ap.add_argument("--azimuth", type=float, default=90.0)
  ap.add_argument("--elevation", type=float, default=-15.0)
  ap.add_argument("--distance", type=float, default=0.8)
  ap.add_argument("--stats-envs", type=int, default=0, help="also measure the tail on this many robots, no video")
  ap.add_argument("--device", default="cpu")
  a = ap.parse_args()
  agent_cfg = load_rl_cfg(a.task)
  cfg = load_env_cfg(a.task, play=True)
  stats = a.stats_envs > 0
  cfg.scene.num_envs = a.stats_envs if stats else 1
  cfg.episode_length_s = max(cfg.episode_length_s, a.seconds + 1)
  if not stats:
    cfg.viewer.width, cfg.viewer.height = 640, 480
  env = ManagerBasedRlEnv(cfg=cfg, device=a.device, render_mode=None if stats else "rgb_array")
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(a.task)(venv, asdict(agent_cfg), device=a.device)
  runner.load(str(a.checkpoint), load_cfg={"actor": True}, strict=True, map_location=a.device)
  policy = runner.get_inference_policy(device=a.device)
  robot = env.scene["robot"]
  tail = [i for i, n in enumerate(robot.joint_names) if n.startswith("rear_")]
  obs, _ = venv.reset()
  if "walk" in env.command_manager.active_terms:
    env.command_manager.get_term("walk").t[:] = 0
  frames, q, qd = [], [], []
  dt = env.step_dt
  for k in range(int(a.seconds / dt)):
    with torch.no_grad():
      obs, *_ = venv.step(policy(obs))
    if k * dt >= a.after:
      q.append(robot.data.joint_pos[:, tail].cpu())
      qd.append(robot.data.joint_vel[:, tail].cpu())
    if not stats:
      cam = env._offline_renderer._cam
      cam.azimuth, cam.elevation, cam.distance = a.azimuth, a.elevation, a.distance
      frames.append(env.render())
  q, qd = torch.stack(q), torch.stack(qd)  # [T, B, J]
  print(f"tail joints after {a.after} s ({q.shape[1]} robots): range p5-p95 (deg) | speed RMS (rad/s)")
  for j, i in enumerate(tail):
    x = torch.rad2deg(q[..., j])
    print(f"  {robot.joint_names[i]:16s} {float(x.quantile(0.95) - x.quantile(0.05)):6.1f} deg | "
          f"{float(qd[..., j].square().mean().sqrt()):.2f} rad/s")
  if not stats:
    out = a.checkpoint.parent / "eval" / f"{a.checkpoint.stem}_side{int(a.azimuth)}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(out, frames, fps=round(1 / dt), macro_block_size=1)
    print(out)


if __name__ == "__main__":
  main()
