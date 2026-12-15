"""[3 -> 2 legs] stand-up on uneven ground, scored per terrain type and difficulty row.

Robots are placed on fixed patches of the r92 terrain (tasks/rough_standup.py): each of bumps /
steps / slope / waves at rows 0, 3, 6, 9 (row 9 = bumps 1.5 cm, steps +-1 cm, slope 10 deg,
waves 1 cm). One 5 s stand-up episode per robot and --episodes rounds.
  stood  = standing on two legs (both feet down, tail up, tilt < 20 deg) for >= 90 % of the last 1 s
  fell   = ended early by a termination (fell over)
With --video, one robot per terrain type at --video-row is filmed side-on, one clip each.

    uv run python scripts/eval_standup_rough.py --checkpoint RUN/model_N.pt [--robots 16] [--episodes 2]

Any stand-up checkpoint can be scored here (the policy is loaded into the rough task).
Writes RUN/eval/<ckpt>_rough.md (and <ckpt>_rough_<type>.mp4).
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
from mjlab_tripod.tasks.rough_standup import standing_two_legs

TASK = "Mjlab-Standup-V4-Rough-Tripod"
TYPES = ("bumps", "steps", "slope", "waves")
ROWS = (0, 3, 6, 9)
HOLD_S = 1.0


def make(args, n, video):
  agent_cfg = load_rl_cfg(args.task)
  cfg = load_env_cfg(args.task, play=True)
  cfg.scene.num_envs = n
  cfg.curriculum.pop("terrain_levels", None)  # fixed patches
  if video:
    cfg.viewer.width, cfg.viewer.height = 640, 480
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode="rgb_array" if video else None)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(args.task)(venv, asdict(agent_cfg), device=args.device)
  runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=args.device)
  return env, venv, runner.get_inference_policy(device=args.device)


def place(env, types, rows):
  t = env.scene.terrain
  t.terrain_types[:] = types
  t.terrain_levels[:] = rows
  t.env_origins[:] = t.terrain_origins[rows, types]


def episode(env, venv, policy, frames=None):
  n, dt = env.num_envs, env.step_dt
  T = int(round(env.cfg.episode_length_s / dt)) - 2
  hold_k = int(HOLD_S / dt)
  obs, _ = venv.reset()
  fell = torch.zeros(n, dtype=torch.bool, device=env.device)
  stood = torch.zeros(n, device=env.device)
  for k in range(T):
    with torch.no_grad():
      obs, _, dones, _ = venv.step(policy(obs))
    fell |= env.termination_manager.terminated
    if k >= T - hold_k:
      stood += (standing_two_legs(env, "feet_ground_contact") & ~fell).float()
    if frames is not None:
      cam = env._offline_renderer._cam
      cam.azimuth, cam.elevation, cam.distance = 90.0, -15.0, 0.8
      frames.append(env.render())
  return fell, stood / hold_k >= 0.9


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--task", default=TASK, help="a rough stand-up task (V4: r92, V6: r96)")
  ap.add_argument("--robots", type=int, default=16, help="per terrain type and row")
  ap.add_argument("--episodes", type=int, default=2)
  ap.add_argument("--video", action="store_true")
  ap.add_argument("--video-row", type=int, default=9)
  ap.add_argument("--device", default="cuda:0")
  a = ap.parse_args()
  out_dir = a.checkpoint.parent / "eval"
  tag = "" if a.task == TASK else "_" + a.task.replace("Mjlab-", "").replace("-Tripod", "")
  out_dir.mkdir(parents=True, exist_ok=True)
  run = f"{a.checkpoint.parent.name}/{a.checkpoint.stem}"

  if a.video:
    env, venv, policy = make(a, 1, True)
    for ti, name in enumerate(TYPES):
      place(env, torch.tensor([ti], device=a.device), torch.tensor([a.video_row], device=a.device))
      frames = []
      fell, stood = episode(env, venv, policy, frames)
      out = out_dir / f"{a.checkpoint.stem}_rough{tag}_{name}.mp4"
      imageio.mimwrite(out, frames, fps=round(1 / env.step_dt), macro_block_size=1)
      print(f"{name} row {a.video_row}: stood {bool(stood[0])}, fell {bool(fell[0])} -> {out}")
    return

  combos = [(ti, r) for ti in range(len(TYPES)) for r in ROWS]
  n = len(combos) * a.robots
  env, venv, policy = make(a, n, False)
  types = torch.tensor([c[0] for c in combos for _ in range(a.robots)], device=a.device)
  rows = torch.tensor([c[1] for c in combos for _ in range(a.robots)], device=a.device)
  place(env, types, rows)
  F = torch.zeros(n, device=a.device)
  S = torch.zeros(n, device=a.device)
  for _ in range(a.episodes):
    fell, stood = episode(env, venv, policy)
    F += fell.float()
    S += stood.float()
  F, S = F / a.episodes, S / a.episodes
  lines = [f"# Rough stand-up eval {run}", "",
           f"[3 -> 2 legs], {a.robots} robots x {a.episodes} episodes per cell. stood = two-leg stance for "
           ">= 90 % of the last 1 s; fell = ended early.", "",
           "| terrain | " + " | ".join(f"row {r}" for r in ROWS) + " |",
           "|---|" + "---|" * len(ROWS)]
  for ti, name in enumerate(TYPES):
    cells = []
    for r in ROWS:
      m = (types == ti) & (rows == r)
      cells.append(f"stood {100 * S[m].mean():.0f} %, fell {100 * F[m].mean():.0f} %")
    lines.append(f"| {name} | " + " | ".join(cells) + " |")
  lines.append(f"| **all** | " + " | ".join(
    f"stood {100 * S[rows == r].mean():.0f} %, fell {100 * F[rows == r].mean():.0f} %" for r in ROWS) + " |")
  md = "\n".join(lines) + "\n"
  print(md)
  (out_dir / f"{a.checkpoint.stem}_rough{tag}.md").write_text(md)


if __name__ == "__main__":
  main()
