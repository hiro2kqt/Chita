"""[3 -> 2 legs] stand-up: how is the robot standing once up? Tail pose, tail load, CoM, push test.

N robots stand up (5 s episodes). After --after s it measures, per robot:
  - each tail joint: mean angle and its error to the r93 target (servo 1..5 = 0, 0, -19, -34, 0 deg);
  - tail on the ground (% of steps) and tail ground force as a share of the weight (mean, p90);
  - CoM ahead of the mid-point of the two main soles along the heading (cm, + = forward).
Push test: at --push-at s each robot gets a sudden trunk speed along its heading, from -V to +V
(- = backward); it counts who falls before the end.

    uv run python scripts/eval_standup_pose.py --task Mjlab-Standup-V5-Flat-Tripod --checkpoint RUN/model_N.pt
Writes RUN/eval/<ckpt>_pose.md.
"""
import argparse
import math
from dataclasses import asdict
from pathlib import Path

import torch

import mjlab_tripod.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.lab_api.math import quat_apply
from mjlab_tripod.tasks.standup_env_cfg import TAIL_POSE_R93, com_ahead

TAIL = ["rear_hip_yaw", "rear_hip_roll", "rear_hip_pitch", "rear_knee", "rear_foot_roll"]
PUSHES = (-0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", default="Mjlab-Standup-V5-Flat-Tripod")
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--robots", type=int, default=16, help="per push level")
  ap.add_argument("--after", type=float, default=3.0)
  ap.add_argument("--push-at", type=float, default=3.5)
  ap.add_argument("--device", default="cuda:0")
  a = ap.parse_args()
  agent_cfg = load_rl_cfg(a.task)
  cfg = load_env_cfg(a.task, play=True)
  n = a.robots * len(PUSHES)
  cfg.scene.num_envs = n
  env = ManagerBasedRlEnv(cfg=cfg, device=a.device)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(a.task)(venv, asdict(agent_cfg), device=a.device)
  runner.load(str(a.checkpoint), load_cfg={"actor": True}, strict=True, map_location=a.device)
  policy = runner.get_inference_policy(device=a.device)
  rob = env.scene["robot"]
  ti = [rob.joint_names.index(j) for j in TAIL]
  tgt = torch.tensor([TAIL_POSE_R93[j] for j in TAIL], device=a.device)
  push = torch.tensor([p for p in PUSHES for _ in range(a.robots)], device=a.device)
  dt = env.step_dt
  T = int(round(cfg.episode_length_s / dt)) - 2
  weight = 7.66
  try:
    weight = float(env.sim.mj_model.body_subtreemass[rob.indexing.root_body_id]) * 9.81
  except Exception:
    pass
  obs, _ = venv.reset()
  fell = torch.zeros(n, dtype=torch.bool, device=a.device)
  q_sum = torch.zeros(n, len(TAIL), device=a.device)
  tail_on, load, com, k_meas = [], [], [], 0
  feet = env.scene["feet_ground_contact"]
  from mjlab.managers.scene_entity_config import SceneEntityCfg
  soles = SceneEntityCfg("robot", site_names=("left_sole", "right_sole"))
  soles.resolve(env.scene)  # called outside a manager: resolve the site ids by hand
  for k in range(T):
    if abs(k * dt - a.push_at) < dt / 2:
      v = rob.data.root_link_vel_w.clone()  # lin(3), ang(3)
      fwd = quat_apply(rob.data.root_link_quat_w, torch.tensor([1.0, 0.0, 0.0], device=a.device).expand(n, 3)).clone()
      fwd[:, 2] = 0.0
      fwd = fwd / fwd.norm(dim=1, keepdim=True).clamp(min=1e-6)
      v[:, :3] += fwd * push[:, None]
      rob.write_root_link_velocity_to_sim(v)
    with torch.no_grad():
      obs, *_ = venv.step(policy(obs))
    fell |= env.termination_manager.terminated
    if a.after <= k * dt < a.push_at:
      q_sum += rob.data.joint_pos[:, ti]
      k_meas += 1
      tail_on.append((feet.data.found[:, 2] > 0).float())
      load.append(feet.data.force[:, 2].norm(dim=-1) / weight)
      com.append(com_ahead(env, soles))
  still = push == 0.0
  qm = q_sum / k_meas
  tail_on, load, com = torch.stack(tail_on), torch.stack(load), torch.stack(com)
  ok = still & ~fell
  run = f"{a.checkpoint.parent.name}/{a.checkpoint.stem}"
  L = [f"# Stand pose eval {run}", "", f"[3 -> 2 legs], task {a.task}, {a.robots} robots per push level; "
       f"pose measured {a.after}-{a.push_at} s on the unpushed robots that did not fall ({int(ok.sum())}).", "",
       "| tail servo | target (deg) | mean (deg) | error (deg) |", "|---|---|---|---|"]
  for i, j in enumerate(TAIL):
    mdeg = math.degrees(float(qm[ok, i].mean()))
    L.append(f"| {i + 1} {j} | {math.degrees(float(tgt[i])):.0f} | {mdeg:.0f} | {mdeg - math.degrees(float(tgt[i])):+.0f} |")
  lo = load[:, ok].flatten()
  L += ["", f"- tail on the ground: {100 * float(tail_on[:, ok].mean()):.0f} % of steps; tail force share of the weight: "
        f"mean {100 * float(lo.mean()):.1f} %, p90 {100 * float(lo.quantile(0.9)):.1f} %",
        f"- CoM ahead of the soles' mid-point: {100 * float(com[:, ok].mean()):+.2f} cm (+ = forward)",
        f"- falls without a push: {int((fell & still).sum())}/{int(still.sum())}", "",
        "Push test: sudden trunk speed along the heading at "
        f"{a.push_at} s (- = backward).", "", "| push (m/s) | " + " | ".join(f"{p:+.1f}" for p in PUSHES) + " |",
        "|---|" + "---|" * len(PUSHES),
        "| fell | " + " | ".join(f"{100 * float(fell[push == p].float().mean()):.0f} %" for p in PUSHES) + " |"]
  md = "\n".join(L) + "\n"
  print(md)
  out = a.checkpoint.parent / "eval"
  out.mkdir(parents=True, exist_ok=True)
  (out / f"{a.checkpoint.stem}_pose.md").write_text(md)


if __name__ == "__main__":
  main()
