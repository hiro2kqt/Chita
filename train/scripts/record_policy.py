"""Record a headless video of a trained checkpoint (no viewer needed).

Picks the newest model_*.pt of the newest run unless --checkpoint is given,
drives one robot through a fixed sequence of velocity commands, and writes an
mp4 next to the checkpoint (videos/<checkpoint>.mp4).

    MUJOCO_GL=egl uv run python scripts/record_policy.py [--checkpoint PATH] [--seconds 12]
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import imageio
import torch

import mjlab_tripod.tasks  # noqa: F401  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Crawl-Flat-Tripod"
# (seconds, vx, vy, yaw rate): forward, stop, turn, backward, sideways, stop
SCRIPT = [(4, 0.10, 0.0, 0.0), (2, 0.0, 0.0, 0.0), (3, 0.0, 0.0, 0.5), (3, -0.08, 0.0, 0.0),
          (3, 0.0, 0.04, 0.0), (3, 0.0, -0.04, 0.0), (2, 0.0, 0.0, 0.0)]


def newest_checkpoint(exp: str) -> Path:
  runs = sorted((Path("logs/rsl_rl") / exp).glob("*/"), key=lambda p: p.stat().st_mtime)
  for run in reversed(runs):
    ckpts = sorted(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if ckpts:
      return ckpts[-1]
  raise SystemExit(f"no checkpoint under logs/rsl_rl/{exp}")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", default=TASK)
  ap.add_argument("--checkpoint", type=Path)
  ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = ap.parse_args()

  agent_cfg = load_rl_cfg(args.task)
  ckpt = args.checkpoint or newest_checkpoint(agent_cfg.experiment_name)
  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.viewer.width, env_cfg.viewer.height = 640, 480  # default 320x240
  # Scripted commands only: no resampling, no heading control, no standing envs.
  tw = env_cfg.commands["twist"]
  tw.resampling_time_range = (1e9, 1e9)
  tw.heading_command = False
  tw.ranges.heading = None
  tw.rel_standing_envs = 0.0
  tw.rel_heading_envs = 0.0
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode="rgb_array")
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(args.task)(venv, asdict(agent_cfg), device=args.device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)

  out = ckpt.parent / "videos" / f"{ckpt.stem}.mp4"
  out.parent.mkdir(exist_ok=True)
  dt = env.step_dt
  fps = round(1 / dt)
  twist = env.command_manager.get_term("twist")
  obs = venv.get_observations()
  with imageio.get_writer(out, fps=fps, macro_block_size=1) as w:
    for seconds, vx, vy, wz in SCRIPT:
      for _ in range(int(seconds / dt)):
        # Hold the scripted command (the command term would resample otherwise).
        twist.vel_command_b[:] = torch.tensor([vx, vy, wz], device=args.device)
        with torch.no_grad():
          obs, *_ = venv.step(policy(obs))
        w.append_data(env.render())
  print(f"checkpoint {ckpt}\nvideo {out}")


if __name__ == "__main__":
  main()
