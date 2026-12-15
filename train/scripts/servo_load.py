"""How hard a velocity-command policy drives the servos, and what the tail does, at several speeds.

For each forward speed, 16 robots walk 6 s (the first 1.5 s ignored). Per actuator: peak and 99th
percentile joint speed against the servo's no-load speed, RMS and 99th percentile torque against
the stall torque (effort_limit) and the continuous torque, and the share of time at the torque
limit. Per foot: share of time on the ground and share of the vertical load it carries.

  uv run python scripts/servo_load.py --task Mjlab-Biped-Fast-Flat-Tripod --checkpoint RUN/model_N.pt \
      --speeds 0.2 0.35 0.6
Writes RUN/eval/<checkpoint>_servo.md.

Walk-imitation tasks (no "twist" command, e.g. Mjlab-Imitate-Omni-Flat-Tripod [3 legs]): pass --walk LABEL;
the robots follow the reference (WALK_OMNI picks the direction) for --seconds, measured speed is the
trunk's ground speed in mm/s, and the table goes to --out (default RUN/eval/<checkpoint>_servo_LABEL.md).
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

import mjlab_tripod.tasks  # noqa: F401  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab_tripod.robot import MODEL_DIR

SETTLE = 1.5
SECONDS = 6.0
FEET = ("left", "right", "tail")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", required=True)
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--speeds", type=float, nargs="+", default=[0.2, 0.35])
  ap.add_argument("--envs", type=int, default=16)
  ap.add_argument("--walk", default=None, help="walk-imitation task: label for this reference")
  ap.add_argument("--seconds", type=float, default=SECONDS)
  ap.add_argument("--out", type=Path, default=None)
  ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = ap.parse_args()
  motor = json.loads((MODEL_DIR / "actuators.json").read_text())
  v_lim, t_stall, t_cont = motor["velocity_limit"], motor["effort_limit"], motor["continuous_effort"]

  agent_cfg = load_rl_cfg(args.task)
  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = args.envs
  if not args.walk:
    tw = env_cfg.commands["twist"]
    tw.resampling_time_range = (1e9, 1e9)
    tw.heading_command = False
    tw.ranges.heading = None
    tw.rel_standing_envs = 0.0
    tw.rel_heading_envs = 0.0
  slip = env_cfg.rewards.get("foot_slip")
  sensor_name = slip.params["sensor_name"] if slip is not None else "feet_ground_contact"
  seconds = args.seconds
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(args.task)(venv, asdict(agent_cfg), device=args.device)
  runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)
  robot = env.scene["robot"]
  sensor = env.scene[sensor_name]
  twist = None if args.walk else env.command_manager.get_term("twist")
  dt = env.step_dt
  names = [robot.joint_names[i] for i in range(len(robot.joint_names))]
  act_names = list(robot.actuator_names) if hasattr(robot, "actuator_names") else None

  out = [f"# Servo load {args.checkpoint.parent.name}/{args.checkpoint.stem}", "",
         f"Servo {motor['motor']}: no-load speed {v_lim} rad/s, stall torque {t_stall} N m, continuous {t_cont} N m.",
         f"{args.envs} robots, {seconds} s per speed, first {SETTLE} s ignored. Speeds as % of the no-load speed,",
         "torques in N m; 'at limit' = share of time within 5 % of the stall torque.", ""]
  for vx in ([None] if args.walk else args.speeds):
    obs, _ = venv.reset()
    if args.walk:
      env.command_manager.get_term("walk").t[:] = 0
    xy0 = robot.data.root_link_pos_w[:, :2].clone()
    cmd = None if args.walk else torch.tensor([vx, 0.0, 0.0], device=args.device)
    qv, tau, down, fz, vel, qp, pitch, height = [], [], [], [], [], [], [], []
    falls = torch.zeros(args.envs, dtype=torch.bool, device=args.device)
    alive = torch.ones(args.envs, dtype=torch.bool, device=args.device)
    xy_last = xy0.clone()
    for k in range(int(seconds / dt)):
      if twist is not None:
        twist.vel_command_b[:] = cmd
      with torch.no_grad():
        obs, _, dones, *_ = venv.step(policy(obs))
      falls |= dones.bool() & (env.episode_length_buf > 0)
      alive &= ~dones.bool()
      xy_last[alive] = robot.data.root_link_pos_w[alive, :2]
      if k * dt < SETTLE:
        continue
      qv.append(robot.data.joint_vel.abs().cpu())
      tau.append(robot.data.actuator_force.abs().cpu())
      down.append((sensor.data.found > 0).float().cpu())
      f = getattr(sensor.data, "force", None)
      if f is not None:
        fz.append(f[..., 2].abs().reshape(args.envs, -1)[:, :3].cpu())
      vel.append(robot.data.root_link_lin_vel_b[:, 0].cpu())
      qp.append(robot.data.joint_pos.cpu())
      g = robot.data.projected_gravity_b
      pitch.append(torch.rad2deg(torch.asin(g[:, 0].clamp(-1, 1))).cpu())  # + nose down
      height.append(robot.data.root_link_pos_w[:, 2].cpu())
    qv, tau, down = torch.cat(qv), torch.cat(tau), torch.cat(down)
    if args.walk:  # ground speed over the whole run (a crawl's body velocity swings inside each step)
      meas = ((xy_last - xy0).norm(dim=1).mean() / seconds).item()
      head = f"## {args.walk}: ground speed {1000 * meas:.1f} mm/s, falls {int(falls.sum())}/{args.envs}"
    else:
      meas = torch.cat(vel).mean().item()
      head = f"## Command {vx:.2f} m/s: measured {meas:.3f} m/s, falls {int(falls.sum())}/{args.envs}"
    out += [head, "",
            "| joint | speed peak | speed p99 | torque rms | torque p99 | at limit |", "|---|---|---|---|---|---|"]
    an = act_names or names[:tau.shape[1]]
    for j, n in enumerate(an):
      jq = qv[:, names.index(n)] if n in names else qv[:, j]
      tj = tau[:, j]
      out.append(f"| {n} | {100 * jq.max() / v_lim:.0f} % | {100 * jq.quantile(0.99) / v_lim:.0f} % | "
                 f"{tj.square().mean().sqrt():.2f} | {tj.quantile(0.99):.2f} | {100 * (tj > 0.95 * t_stall).float().mean():.0f} % |")
    out += ["", "| foot | on the ground | share of vertical load |", "|---|---|---|"]
    load = torch.cat(fz) if fz else None
    for i, n in enumerate(FEET[:down.shape[1]]):
      share = f"{100 * load[:, i].sum() / load.sum():.0f} %" if load is not None else "-"
      out.append(f"| {n} | {100 * down[:, i].mean():.0f} % | {share} |")
    # Gait: touchdowns of the main feet per second (both feet), step length = speed / step rate.
    dn = down.reshape(-1, args.envs, down.shape[1])
    td = ((dn[1:, :, :2] > 0) & (dn[:-1, :, :2] == 0)).float().sum().item()
    span = (dn.shape[0] - 1) * dt * args.envs
    rate = td / span if span else 0.0
    qp = torch.cat(qp).reshape(-1, args.envs, len(names))

    def amp(n):
      if n not in names:
        return float("nan")
      x = qp[:, :, names.index(n)]
      return torch.rad2deg(x.quantile(0.95, dim=0) - x.quantile(0.05, dim=0)).mean().item()

    flight = (dn[:, :, :2].sum(-1) == 0).float().mean().item()
    out += ["", "| gait | value |", "|---|---|",
            f"| trunk pitch, mean (+ nose down) | {torch.cat(pitch).mean():.1f} deg |",
            f"| trunk height, mean | {100 * torch.cat(height).mean():.1f} cm |",
            f"| step rate (main feet) | {rate:.2f} steps/s |",
            f"| step length | {100 * meas / rate if rate else float('nan'):.1f} cm |",
            f"| flight (both main feet up) | {100 * flight:.0f} % |",
            f"| hip yaw swing L / R (p5-p95) | {amp('left_hip_yaw'):.0f} / {amp('right_hip_yaw'):.0f} deg |",
            f"| hip pitch swing L / R | {amp('left_hip_pitch'):.0f} / {amp('right_hip_pitch'):.0f} deg |",
            f"| tail yaw / pitch swing | {amp('rear_hip_yaw'):.0f} / {amp('rear_hip_pitch'):.0f} deg |"]
    out.append("")
  dst = args.out or (args.checkpoint.parent / "eval" /
                     (f"{args.checkpoint.stem}_servo_{args.walk}.md" if args.walk else f"{args.checkpoint.stem}_servo.md"))
  dst.parent.mkdir(parents=True, exist_ok=True)
  dst.write_text("\n".join(out) + "\n")
  print("\n".join(out))


if __name__ == "__main__":
  main()
