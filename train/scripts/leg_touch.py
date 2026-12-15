"""How often do the two main legs touch each other (contacts between left_* and right_* geoms)?"""
import sys, os, numpy as np, torch, mujoco
from dataclasses import asdict
import mjlab_tripod.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
T, ck = sys.argv[1], sys.argv[2]
cfg = load_env_cfg(T, play=True); cfg.scene.num_envs = 1
env = ManagerBasedRlEnv(cfg=cfg, device="cpu"); venv = RslRlVecEnvWrapper(env)
r = load_runner_cls(T)(venv, asdict(load_rl_cfg(T)), device="cpu")
r.load(ck, load_cfg={"actor": True}, strict=True, map_location="cpu"); pol = r.get_inference_policy(device="cpu")
m = env.sim.mj_model; d = mujoco.MjData(m)
nm = lambda g: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").split("/")[-1]
L = [g for g in range(m.ngeom) if nm(g).startswith("left_") and (m.geom_contype[g] | m.geom_conaffinity[g])]
R = [g for g in range(m.ngeom) if nm(g).startswith("right_") and (m.geom_contype[g] | m.geom_conaffinity[g])]
vis = lambda side: [g for g in range(m.ngeom) if nm(g).startswith(side)]
LV, RV = vis("left_"), vis("right_")
obs, _ = venv.reset(); touch = 0; overlap = 0; pairs = {}; n = 0; ft = np.zeros(6)
for k in range(250):
  with torch.no_grad(): obs, *_ = venv.step(pol(obs))
  if k * env.step_dt < 2.5: continue
  d.qpos[:] = env.sim.data.qpos[0].numpy(); mujoco.mj_forward(m, d); n += 1
  hit = False
  for c in d.contact[:d.ncon]:
    if (c.geom1 in L and c.geom2 in R) or (c.geom1 in R and c.geom2 in L):
      hit = True; key = tuple(sorted((nm(c.geom1), nm(c.geom2)))); pairs[key] = pairs.get(key, 0) + 1
  touch += hit
  mind = min(mujoco.mj_geomDistance(m, d, a, b, 0.02, ft) for a in LV for b in RV)
  overlap += mind < 0
print(f"after 2.5 s, {n} steps: collision shapes of the two legs touching {100*touch/n:.0f} % of steps; visual parts overlapping {100*overlap/n:.0f} %; pairs {pairs}", flush=True)
print("collision geoms left:", [nm(g) for g in L], flush=True)
sys.stdout.flush(); os._exit(0)
