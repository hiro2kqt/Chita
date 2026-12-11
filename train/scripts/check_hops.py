"""Hops: per-foot air-phase durations, trunk vertical motion, joint speeds, walking forward level.

    uv run python scripts/check_hops.py TASK CHECKPOINT VX
"""
import sys
from dataclasses import asdict
import torch
import mjlab_tripod.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
task, ck, vx = sys.argv[1], sys.argv[2], float(sys.argv[3]); D = "cuda:0"; N = 16
cfg = load_env_cfg(task, play=True); cfg.scene.num_envs = N
tw = cfg.commands["twist"]; tw.resampling_time_range = (1e9, 1e9); tw.heading_command = False; tw.ranges.heading = None
tw.rel_standing_envs = 0.0; tw.rel_heading_envs = 0.0; cfg.commands["lean"].resampling_time_range = (1e9, 1e9)
ag = load_rl_cfg(task)
env = ManagerBasedRlEnv(cfg=cfg, device=D); venv = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
r = load_runner_cls(task)(venv, asdict(ag), device=D); r.load(ck, load_cfg={"actor": True}, strict=True, map_location=D)
pol = r.get_inference_policy(device=D); s = env.scene["feet_ground_contact"]; rob = env.scene["robot"]
obs, _ = venv.reset(); env.command_manager.get_term("lean").target[:] = 0
F, Z, VZ, QD = [], [], [], []
for k in range(400):
  env.command_manager.get_term("twist").vel_command_b[:] = torch.tensor((vx, 0, 0), device=D)
  with torch.no_grad(): obs, *_ = venv.step(pol(obs))
  if k < 100: continue
  F.append((s.data.found > 0).cpu()); Z.append(rob.data.root_link_pos_w[:, 2].cpu())
  VZ.append(rob.data.root_link_lin_vel_w[:, 2].cpu()); QD.append(rob.data.joint_vel.abs().cpu())
F = torch.stack(F); Z = torch.stack(Z); VZ = torch.stack(VZ); QD = torch.stack(QD); dt = env.step_dt
for f, n in enumerate(("left", "right", "rear")):
  durs = []
  for e in range(N):
    c = F[:, e, f].int().tolist(); run = 0
    for v in c:
      if v == 0: run += 1
      elif run: durs.append(run * dt); run = 0
  d = torch.tensor(durs) if durs else torch.tensor([0.0])
  print(f"{n:5s} lifts/s {len(durs) / N / (F.shape[0] * dt):.2f}  air time mean {1000 * d.mean():.0f} ms  "
        f"share of lifts < 100 ms {100 * (d < 0.1).float().mean():.0f}%")
print(f"trunk height std {1000 * Z.std(0).mean():.1f} mm, vertical speed rms {1000 * VZ.pow(2).mean().sqrt():.0f} mm/s")
print(f"joint speed rms {QD.pow(2).mean().sqrt():.2f} rad/s, p99 {QD.flatten().quantile(0.99):.2f} rad/s")
