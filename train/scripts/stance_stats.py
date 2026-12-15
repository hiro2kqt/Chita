"""Stance stats after 3 s (16 robots): trunk roll / pitch, height, left-right leg joint asymmetry."""
import sys, math, torch
from dataclasses import asdict
import mjlab_tripod.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
T, ck = sys.argv[1], sys.argv[2]
cfg = load_env_cfg(T, play=True); cfg.scene.num_envs = 16
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); venv = RslRlVecEnvWrapper(env)
r = load_runner_cls(T)(venv, asdict(load_rl_cfg(T)), device="cuda:0")
r.load(ck, load_cfg={"actor": True}, strict=True, map_location="cuda:0"); pol = r.get_inference_policy(device="cuda:0")
rob = env.scene["robot"]; obs, _ = venv.reset(); g, z, q = [], [], []
for k in range(240):
  with torch.no_grad(): obs, *_ = venv.step(pol(obs))
  if k * env.step_dt >= 3.0:
    g.append(rob.data.projected_gravity_b.clone()); z.append(rob.data.root_link_pos_w[:, 2].clone()); q.append(rob.data.joint_pos.clone())
g = torch.stack(g).mean(0); z = torch.stack(z).mean(0); q = torch.stack(q).mean(0)
roll = torch.rad2deg(torch.atan2(-g[:, 1], -g[:, 2])); pitch = torch.rad2deg(torch.atan2(g[:, 0], -g[:, 2]))
print(f"trunk roll mean {roll.mean():+.1f} deg (|roll| mean {roll.abs().mean():.1f}, per robot {roll.min():+.1f}..{roll.max():+.1f}); pitch {pitch.mean():+.1f} deg ({pitch.min():+.1f}..{pitch.max():+.1f}); height {100*z.mean():.1f} cm")
n = rob.joint_names
for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch"):
  l, rr = q[:, n.index("left_" + j)], q[:, n.index("right_" + j)]
  print(f"  {j:12s} left {math.degrees(float(l.mean())):+6.1f}  right {math.degrees(float(rr.mean())):+6.1f} deg")
sys.stdout.flush(); import os; os._exit(0)
