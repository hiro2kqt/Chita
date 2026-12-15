"""Bank of settled lying poses for the r89 recovery task [any fall -> 3 legs].

Drops many robots the r88 way (random orientation from 10-20 cm, random joints, tumbling), holds every
joint at its starting angle (servos powered, keeping their last target) and lets them settle for
--settle seconds. Robots that are then at rest (trunk and joints nearly still) are saved:
root position (relative to the env origin), root quaternion (w, x, y, z) and joint angles.

  uv run python scripts/gen_lying_bank.py --out lying_bank.pt [--count 20000 --envs 4096]
"""

import argparse
from pathlib import Path

import torch

import mjlab_tripod.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab_tripod.tasks.recover_env_cfg import hold_action

TASK = "Mjlab-RecoverStatic-Drop-Flat-Tripod"


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--count", type=int, default=20000)
  ap.add_argument("--envs", type=int, default=4096)
  ap.add_argument("--settle", type=float, default=2.0)
  ap.add_argument("--device", default="cuda:0")
  a = ap.parse_args()
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = a.envs
  env = ManagerBasedRlEnv(cfg=cfg, device=a.device)
  robot = env.scene["robot"]
  keep = {"root_pos": [], "root_quat": [], "joint_pos": []}
  n, rounds = 0, 0
  tilts = []
  while n < a.count:
    env.reset()
    hold = hold_action(env).clone()
    for _ in range(int(a.settle / env.step_dt)):
      env.step(hold)
    d = robot.data
    still = (d.root_link_lin_vel_w.norm(dim=1) < 0.01) & (d.root_link_ang_vel_w.norm(dim=1) < 0.05) \
        & (d.joint_vel.abs().max(dim=1).values < 0.05)
    keep["root_pos"].append((d.root_link_pos_w - env.scene.env_origins)[still].cpu())
    keep["root_quat"].append(d.root_link_quat_w[still].cpu())
    keep["joint_pos"].append(d.joint_pos[still].cpu())
    tilts.append(torch.rad2deg(torch.acos((-d.projected_gravity_b[still, 2]).clamp(-1, 1))).cpu())
    n += int(still.sum())
    rounds += 1
    print(f"round {rounds}: {int(still.sum())}/{a.envs} at rest, total {n}", flush=True)
  bank = {k: torch.cat(v)[:a.count] for k, v in keep.items()}
  t = torch.cat(tilts)[:a.count]
  torch.save(bank, a.out)
  print(f"saved {a.out}: {len(t)} poses; tilt < 45 deg {100 * (t < 45).float().mean():.0f} %, "
        f"45-135 {100 * ((t >= 45) & (t <= 135)).float().mean():.0f} %, > 135 {100 * (t > 135).float().mean():.0f} %")


if __name__ == "__main__":
  main()
