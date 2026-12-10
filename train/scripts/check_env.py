"""Smoke test: build the task on CPU, step it with random actions, report.

    uv run python scripts/check_env.py [TASK_ID] [NUM_ENVS] [STEPS]
"""

import sys
import time

import torch

import mjlab_tripod.tasks  # noqa: F401  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

task = sys.argv[1] if len(sys.argv) > 1 else "Mjlab-Crawl-Flat-Tripod"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 100

cfg = load_env_cfg(task)
cfg.scene.num_envs = n
env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
obs, _ = env.reset()
for k, v in obs.items():
  print(f"obs[{k}]: {tuple(v.shape)}")
print("actions:", env.action_manager.total_action_dim)
sc = env.scene.sensors["self_collision"].data.found
print("self-collision contacts at reset (per env):", sc.reshape(n, -1).sum(-1).tolist())

for _ in range(10):  # warm-up: first steps JIT-compile the Warp kernels
  env.step(torch.zeros(n, env.action_manager.total_action_dim))
t0 = time.time()
total = torch.zeros(n)
dones = 0
for _ in range(steps):
  a = 0.3 * torch.randn(n, env.action_manager.total_action_dim)
  obs, rew, term, trunc, info = env.step(a)
  total += rew
  dones += int((term | trunc).sum())
dt = time.time() - t0
print(f"{steps} steps x {n} envs in {dt:.1f} s -> {steps * n / dt:.0f} env-steps/s on CPU")
print(f"mean return {total.mean():.2f}, episode ends {dones}")
for name, val in info.get("log", {}).items():
  if name.startswith("Episode_Reward") or name.startswith("Episode_Termination"):
    print(f"  {name}: {float(val):.3f}")
