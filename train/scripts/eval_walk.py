"""How well does a walk-imitation checkpoint (Mjlab-Imitate-Walk-Flat-Tripod) walk?

N robots run the whole reference from the start. Measured: forward trunk travel
against the reference, sideways drift, falls, joint error, and per foot the
share of its "up" steps with the foot really >= 1 cm off the ground. With
--video, one robot is also recorded (camera on the side of the current swing
foot), but only if some foot really lifted (the clip is skipped otherwise).

    WALK_KEYFRAMES=... TRIPOD_MODEL=... uv run python scripts/eval_walk.py --checkpoint PATH [--robots 16] [--video]

Writes <run>/eval/<ckpt>_walk.md (and <ckpt>_walk.mp4).
"""

import argparse
import math

import mujoco
from dataclasses import asdict
from pathlib import Path

import imageio
import numpy as np
import torch

import mjlab_tripod.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Imitate-Walk-Flat-Tripod"
FEET = ("left", "right", "rear")
SIDE = {0: 70.0, 1: -70.0, 2: 180.0}  # camera azimuth offset (deg) facing each foot


def draw_path(env, pts, rgba, width=0.003):
  """Add a polyline of world points (N, 3) to the offscreen renderer's scene."""
  scn = env._offline_renderer.renderer.scene
  for a, b in zip(pts[:-1], pts[1:]):
    if scn.ngeom >= scn.maxgeom:
      return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.array(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, a, b)
    scn.ngeom += 1


def render_paths(env, paths):
  """env.render() plus polylines: paths = [(points, rgba, width), ...]."""
  r = env._offline_renderer
  r.update(env.sim.data, debug_vis_callback=getattr(env, "update_visualizers", None))
  for pts, rgba, w in paths:
    if len(pts) > 1:
      draw_path(env, np.asarray(pts, float), rgba, w)
  return r.render()


def run(args, video):
  agent_cfg = load_rl_cfg(args.task)
  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = 1 if video else args.robots
  if video:
    env_cfg.viewer.width, env_cfg.viewer.height = 960, 640
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode="rgb_array" if video else None)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(args.task)(venv, asdict(agent_cfg), device=args.device)
  runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)
  term = env.command_manager.get_term("walk")
  robot, sensor = env.scene["robot"], env.scene["feet_ground_contact"]
  heights = env.scene["foot_height_scan"]
  n, dev = env.num_envs, args.device
  obs, _ = venv.reset()
  term.t[:] = 0
  fell = torch.zeros(n, dtype=torch.bool, device=dev)
  err = torch.zeros(n, device=dev)
  upw = torch.zeros(n, 3, device=dev)
  upok = torch.zeros(n, 3, device=dev)
  tw_ids = torch.tensor(robot.find_joints(("rear_hip_yaw", "rear_hip_roll", "rear_foot_roll"), preserve_order=True)[0], device=dev)
  tw_sum = torch.zeros(2, device=dev)  # summed squared twist speed: tail down, tail up
  tw_cnt = torch.zeros(2, device=dev)
  frames, frames_top, lifted = [], [], False
  trail, goal = [], []  # trunk path and reference path (world), every 5 steps
  start = term.trunk_xy().clone()
  d_last = torch.zeros(n, 2, device=dev)
  turned = torch.zeros(n, device=dev)  # unwrapped trunk heading change while alive
  h_prev = robot.data.heading_w.clone()
  n_alive = torch.zeros(n, device=dev)
  yaw0 = robot.data.heading_w.clone()  # travel is measured in each robot's start frame
  # a looping reference runs past its file: walk the whole episode
  n_steps = int(env.max_episode_length) - 2 if getattr(term, "loop", False) else term.T
  for k in range(n_steps):
    with torch.no_grad():
      obs, _, dones, *_ = venv.step(policy(obs))
    fell |= dones.bool()  # a robot that resets stops counting; its travel is kept from before
    alive = ~fell
    if not alive.any():
      break
    d_last[alive] = (term.trunk_xy() - start)[alive]
    dh = torch.remainder(robot.data.heading_w - h_prev + math.pi, 2 * math.pi) - math.pi
    turned += torch.where(alive, dh, torch.zeros_like(dh))
    h_prev = robot.data.heading_w.clone()
    n_alive += alive.float()
    i = term._i()
    q = robot.data.joint_pos[:, term.actuated]
    err += alive.float() * (q - term.ref_q()[:, term.actuated]).abs().mean(dim=1)
    qd2 = (robot.data.joint_vel[:, tw_ids] ** 2).mean(dim=1)
    tail_down = sensor.data.found[:, 2] > 0
    for j2, msk in enumerate((tail_down & alive, ~tail_down & alive)):
      tw_sum[j2] += qd2[msk].sum()
      tw_cnt[j2] += msk.sum()
    f, up = term.F[i], term.U[i]
    for j in range(3):
      want = ((f == j) & up & alive).float()
      really = ((sensor.data.found[:, j] == 0) & (heights.data.heights[:, j] >= 0.01)).float()
      upw[:, j] += want
      upok[:, j] += want * really
    if video:
      from PIL import Image, ImageDraw
      fj = int(f[0])
      lifted |= bool(upok[0].sum() > 0)
      if args.fixed_cam is None:
        env._offline_renderer._cam.azimuth = math.degrees(robot.data.heading_w[0].item()) + SIDE.get(fj, 120.0)
      else:  # one view for the whole clip, relative to the start heading
        env._offline_renderer._cam.azimuth = math.degrees(yaw0[0].item()) + args.fixed_cam
      org = env.scene.env_origins[0].cpu().numpy()
      if k % 5 == 0:
        trail.append(np.r_[org[:2] + term.trunk_xy()[0].cpu().numpy(), org[2] + 0.002])
        goal.append(np.r_[org[:2] + term.target_xy()[0].cpu().numpy(), org[2] + 0.0015] if hasattr(term, "target_xy") else trail[-1])
      paths = []
      if args.path:  # thin raw trunk path, thick paths averaged over one gait cycle
        win = max(4, int(getattr(term, "L", 100) / 5))  # one gait cycle: the trunk sways once per cycle
        sm = lambda p: [np.mean(p[max(0, j - win):j + 1], axis=0) for j in range(len(p))]
        paths = [(trail, (0.95, 0.1, 0.45, 0.35), 0.0012), (sm(goal), (0.1, 0.75, 0.3, 1.0), 0.003),
                 (sm(trail), (0.95, 0.1, 0.45, 1.0), 0.004)]
      im = Image.fromarray(render_paths(env, paths) if paths else env.render())
      dr = ImageDraw.Draw(im)
      dr.rectangle((0, 0, im.width, 46), fill=(0, 0, 0))
      xy = term.trunk_xy()[0] - start[0]
      ref = term.ref_xy()[0] if hasattr(term, "ref_xy") else term.XY[i[0]] - term.XY[0]
      dr.multiline_text((8, 5), f"step foot: {FEET[fj] if fj < 3 else '-'} ({'UP' if up[0] else 'down'} in the reference)   "
                        f"t {k * env.step_dt:.1f} s\ntrunk x {100 * xy[0]:+.1f} cm (reference {100 * ref[0]:+.1f}), "
                        f"y {100 * xy[1]:+.1f} cm", fill=(255, 255, 255), spacing=5, font_size=15)
      frames.append(np.asarray(im))
      if args.top:  # same instant from above, walking direction (start heading) up
        cam = env._offline_renderer._cam
        az, el, dist = cam.azimuth, cam.elevation, cam.distance
        cam.azimuth, cam.elevation = math.degrees(yaw0[0].item()), -89.9
        imt = Image.fromarray(render_paths(env, paths) if paths else env.render())
        ImageDraw.Draw(imt).text((8, 5), f"top view   t {k * env.step_dt:.1f} s", fill=(255, 255, 255), font_size=15)
        frames_top.append(np.asarray(imt))
        cam.azimuth, cam.elevation, cam.distance = az, el, dist
  d = d_last
  c, s_ = torch.cos(yaw0), torch.sin(yaw0)
  d = torch.stack([c * d[:, 0] + s_ * d[:, 1], -s_ * d[:, 0] + c * d[:, 1]], dim=1)
  return dict(yaw0=yaw0, env=env, fell=fell, err=err / n_alive.clamp(min=1), upw=upw, upok=upok, d=d, ref=term.ref_xy() if hasattr(term, "ref_xy") else term.XY[term._i()] - term.XY[0],
              frames=frames, frames_top=frames_top, lifted=lifted, dt=env.step_dt, T=n_steps, k=k,
              twist=(tw_sum / tw_cnt.clamp(min=1)).sqrt().tolist(), turned=turned,
              ref_turn=float((term.target_yaw() - (term.h0 if getattr(term, "spawn_frame", False) else 0))[0]) if hasattr(term, "target_yaw") else 0.0)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", default=TASK)
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--robots", type=int, default=16)
  ap.add_argument("--video", action="store_true")
  ap.add_argument("--video-only", action="store_true", help="skip the N-robot table")
  ap.add_argument("--path", action="store_true", help="draw the trunk path (pink) and the reference path (green)")
  ap.add_argument("--top", action="store_true", help="also record a top view of the same run (_top.mp4)")
  ap.add_argument("--want-fall", type=int, default=0, help="record single-robot clips until one falls (max attempts)")
  ap.add_argument("--fixed-cam", type=float, default=60.0, help="fixed camera azimuth (deg) from the start heading")
  ap.add_argument("--follow-foot", action="store_true", help="turn the camera to face each swing foot instead")
  ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = ap.parse_args()
  if args.follow_foot:
    args.fixed_cam = None
  out = args.checkpoint.parent / "eval"
  out.mkdir(exist_ok=True)
  stem = args.checkpoint.stem
  if args.want_fall:  # retry single-robot clips (random spawn each time) until one falls
    for attempt in range(args.want_fall):
      v = run(args, video=True)
      v["env"].close()
      print(f"attempt {attempt + 1}: fell {bool(v['fell'][0])} at {v['k'] * v['dt']:.1f} s", flush=True)
      if bool(v["fell"][0]):
        mp4 = out / f"{stem}_walk_fall.mp4"
        imageio.mimwrite(mp4, v["frames"], fps=round(1 / v["dt"]), macro_block_size=1)
        print(f"video {mp4}")
        return
    print("no fall in", args.want_fall, "attempts")
    return
  if args.video_only:
    v = run(args, video=True)
    mp4 = out / f"{stem}_walk_cam{'' if args.fixed_cam is None else int(args.fixed_cam)}.mp4"
    imageio.mimwrite(mp4, v["frames"], fps=round(1 / v["dt"]), macro_block_size=1)
    print(f"video {mp4}")
    if v["frames_top"]:
      mp4 = out / f"{stem}_walk_top.mp4"
      imageio.mimwrite(mp4, v["frames_top"], fps=round(1 / v["dt"]), macro_block_size=1)
      print(f"video {mp4}")
    return
  r = run(args, video=False)
  ok = ~r["fell"]
  share = lambda j: (100 * (r["upok"][ok, j] / r["upw"][ok, j].clamp(min=1)).mean().item()) if ok.any() else float("nan")
  lines = [f"# Walk eval {args.checkpoint.parent.name}/{stem}", "",
           f"{args.robots} robots, reference {r['T'] * r['dt']:.1f} s, stopped at {r['k'] * r['dt']:.1f} s.", "",
           "| falls | forward (cm, ref) | drift y (cm) | joint error (rad) | left up | right up | rear up |",
           "|---|---|---|---|---|---|---|",
           f"| {int(r['fell'].sum())}/{args.robots} | {100 * r['d'][ok, 0].mean():.1f} ({100 * r['ref'][0, 0]:.1f}) | "
           f"{100 * r['d'][ok, 1].abs().mean():.1f} | {r['err'][ok].mean():.3f} | {share(0):.0f}% | {share(1):.0f}% | {share(2):.0f}% |"
           if ok.any() else f"| {int(r['fell'].sum())}/{args.robots} | - | - | - | - | - | - |"]
  lines += ["", f"Trunk turned {math.degrees(r['turned'][ok].mean()):+.0f} deg on average "
            f"(min {math.degrees(r['turned'][ok].min()):+.0f}, max {math.degrees(r['turned'][ok].max()):+.0f}; "
            f"reference {math.degrees(r['ref_turn']):+.0f} deg)." if ok.any() else "Trunk turn: no robot finished."]
  lines += ["", f"Tail twist (rms speed of rear hip yaw, hip roll, T-bar roll): {r['twist'][0]:.2f} rad/s "
            f"with the tail foot down, {r['twist'][1]:.2f} rad/s while it swings."]
  lines += ["", "Travel is in each robot's start frame. Per robot: start yaw (deg), forward / sideways (cm).", ""]
  lines += [" ".join(f"{math.degrees(a):+.0f}:{100 * x:+.1f}/{100 * y:+.1f}" for a, (x, y) in
                     zip(r["yaw0"].tolist(), r["d"].tolist()))]
  (out / f"{stem}_walk.md").write_text("\n".join(lines) + "\n")
  print("\n".join(lines))
  if args.video:
    r["env"].close()
    v = run(args, video=True)
    if v["lifted"]:
      mp4 = out / f"{stem}_walk.mp4"
      imageio.mimwrite(mp4, v["frames"], fps=round(1 / v["dt"]), macro_block_size=1)
      print(f"video {mp4}")
    else:
      print("no foot really lifted: no video")


if __name__ == "__main__":
  main()
