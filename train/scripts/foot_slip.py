"""Foot slip at the ground, not at the sole centre: a box foot that pivots on a corner or edge moves its
centre without sliding. Each step, the box corners within 1.5 mm of the ground are 'touching'; slip is
the xy speed of a touching corner between two steps in which it touches. Also reports how far the sole
centre moved per stance, so pivoting (centre moves, corners stay) and sliding (corners move) separate.

  uv run python scripts/foot_slip.py --task T --checkpoint RUN/model.pt [--envs 16 --seconds 20]
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import mujoco
import torch

import mjlab_tripod.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

FEET = (("left", "left_foot_collision"), ("right", "right_foot_collision"), ("tail", "rear_foot_collision"))
TOUCH = 0.0015
SETTLE = 1.5


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", required=True)
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--envs", type=int, default=16)
  ap.add_argument("--seconds", type=float, default=20.0)
  ap.add_argument("--device", default="cuda:0")
  a = ap.parse_args()
  agent_cfg = load_rl_cfg(a.task)
  env_cfg = load_env_cfg(a.task, play=True)
  env_cfg.scene.num_envs = a.envs
  env = ManagerBasedRlEnv(cfg=env_cfg, device=a.device)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(a.task)(venv, asdict(agent_cfg), device=a.device)
  runner.load(str(a.checkpoint), load_cfg={"actor": True}, strict=True, map_location=a.device)
  policy = runner.get_inference_policy(device=a.device)
  m = env.sim.mj_model
  names = [m.geom(i).name for i in range(m.ngeom)]
  gids = [next(i for i, n in enumerate(names) if n.endswith(g)) for _, g in FEET]
  half = torch.tensor([m.geom_size[g] for g in gids], device=a.device, dtype=torch.float32)  # [F,3]
  sgn = torch.tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)],
                     device=a.device, dtype=torch.float32)  # [8,3]
  local = sgn[None] * half[:, None]  # [F,8,3]
  robot = env.scene["robot"]
  dt = env.step_dt

  def corners():
    d = env.sim.data
    p = d.geom_xpos[:, gids]  # [B,F,3]
    R = d.geom_xmat[:, gids].reshape(a.envs, len(gids), 3, 3)
    return p[:, :, None] + torch.einsum("bfij,fkj->bfki", R, local)  # [B,F,8,3]

  obs, _ = venv.reset()
  if "walk" in env.command_manager.active_terms:
    env.command_manager.get_term("walk").t[:] = 0
  xy0 = robot.data.root_link_pos_w[:, :2].clone()
  prev = corners()
  sp, touch_steps, slide_steps = [[] for _ in FEET], torch.zeros(len(FEET)), torch.zeros(len(FEET))
  slid = torch.zeros(len(FEET))
  for k in range(int(a.seconds / dt)):
    with torch.no_grad():
      obs, *_ = venv.step(policy(obs))
    c = corners()
    if k * dt >= SETTLE:
      both = (c[..., 2] < TOUCH) & (prev[..., 2] < TOUCH)  # [B,F,8]
      v = (c[..., :2] - prev[..., :2]).norm(dim=-1) / dt  # [B,F,8]
      vmin = torch.where(both, v, torch.full_like(v, float("inf"))).min(dim=-1).values  # slowest touching corner
      ok = torch.isfinite(vmin)  # [B,F]
      for f in range(len(FEET)):
        x = vmin[:, f][ok[:, f]]
        sp[f].append(x.cpu())
        touch_steps[f] += ok[:, f].sum().cpu()
        slide_steps[f] += (x > 0.01).sum().cpu()
        slid[f] += (x * dt).sum().cpu()
    prev = c
  travel = (robot.data.root_link_pos_w[:, :2] - xy0).norm(dim=1).sum().item()
  print(f"## {a.checkpoint.parent.name}/{a.checkpoint.stem}: trunk {1000 * travel / a.envs / a.seconds:.1f} mm/s")
  print("| foot | slid on the ground (mm/s) | slip speed median / p90 (mm/s) | time sliding > 10 mm/s | slid / trunk travel |")
  print("|---|---|---|---|---|")
  for f, (n, _) in enumerate(FEET):
    x = torch.cat(sp[f])
    print(f"| {n} | {1000 * slid[f] / a.envs / a.seconds:.1f} | {1000 * x.median():.1f} / {1000 * x.quantile(0.9):.1f} | "
          f"{100 * slide_steps[f] / max(touch_steps[f], 1):.0f} % | {100 * slid[f] / max(travel, 1e-6):.0f} % |")


if __name__ == "__main__":
  main()
