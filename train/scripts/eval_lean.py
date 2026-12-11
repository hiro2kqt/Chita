"""How well does a lean checkpoint walk while holding each body lean?

Every robot gets one fixed combination of walk command x lean target (tilt,
direction); all combinations run in parallel. Measures, over the settled part:
speed along the commanded axis (% of command), lean error, actual tilt, falls;
and, with a level body, the gait: per-foot ground time, step rate, stance slip,
heading twist.

    uv run python scripts/eval_lean.py --checkpoint PATH [--robots 4] [--video | --video-only] [--tour full]

Lean direction: 0 = nose down, 90 = left side down, 180 = nose up, 270 = right
side down (trunk frame). Writes <run>/eval/<ckpt>_lean.md and _lean.png; with
--video a scripted tour (robot 0) to <run>/eval/<ckpt>_lean_tour_<short/full>.mp4.
"""

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio
import matplotlib.pyplot as plt
import numpy as np
import torch

import mjlab_tripod.tasks  # noqa: F401  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Lean-Flat-Tripod"
WALKS = [  # name, vx, vy, wz
  ("stand", 0.0, 0.0, 0.0),
  ("forward 0.12", 0.12, 0.0, 0.0),
  ("backward 0.08", -0.08, 0.0, 0.0),
  ("left 0.06", 0.0, 0.06, 0.0),
  ("right 0.06", 0.0, -0.06, 0.0),
  ("turn left 0.5", 0.0, 0.0, 0.5),
  ("turn right 0.5", 0.0, 0.0, -0.5),
]
TILTS = (15.0, 30.0)
DIRS = tuple(range(0, 360, 45))
LEANS = [(0.0, 0.0)] + [(t, float(d)) for t in TILTS for d in DIRS]
DIR_NAMES = {0: "nose down", 90: "left down", 180: "nose up", 270: "right down"}
SECONDS, SETTLE = 8.0, 2.0
FEET = ("left", "right", "rear")  # order of the foot contact sensor
# Video tour: seconds, vx, vy, wz, tilt, direction
TOUR = [(3, 0.0, 0.0, 0.0, 0, 0)]
TOUR += [(3, 0.12, 0.0, 0.0, 20, d) for d in DIRS]
TOUR += [(4, 0.0, 0.06, 0.0, 30, 90), (4, 0.0, -0.06, 0.0, 30, 270)]
TOUR += [(4, 0.0, 0.0, 0.5, 30, 0), (4, 0.0, 0.0, -0.5, 30, 180), (3, 0.0, 0.0, 0.0, 0, 0)]
# Full tour (--tour full, ~6 min): every walk, level then 15 and 30 deg in 8 directions.
# Level tour (--tour level, ~45 s): every walk with the body level, 6 s each.
TOUR_LEVEL = [(6, vx, vy, wz, 0, 0) for _n, vx, vy, wz in WALKS] + [(3, 0.0, 0.0, 0.0, 0, 0)]
TOUR_FULL = []
for _name, _vx, _vy, _wz in WALKS:
  TOUR_FULL.append((3, _vx, _vy, _wz, 0, 0))
  TOUR_FULL += [(2.5, _vx, _vy, _wz, t, d) for t in TILTS for d in DIRS]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", default=TASK)
  ap.add_argument("--checkpoint", type=Path, required=True)
  ap.add_argument("--robots", type=int, default=4, help="robots per combination")
  ap.add_argument("--video", action="store_true", help="also record the scripted tour")
  ap.add_argument("--video-only", action="store_true", help="only the tour, one robot")
  ap.add_argument("--tour", choices=("short", "full", "level"), default="short",
                  help="short: ~1 min highlights; full: every walk x 17 leans, ~6 min; level: every walk, body level")
  ap.add_argument("--speed-scale", type=float, default=1.0,
                  help="scale every walk/tour command (0.5 for Mjlab-Lean-Slow-Flat-Tripod)")
  ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = ap.parse_args()
  if args.speed_scale != 1.0:
    k = args.speed_scale
    WALKS[:] = [(n.split(" ")[0] + (" " + n.split(" ")[1] if n.split(" ")[0] == "turn" else "")
                 + (f" {abs(vx or vy or wz) * k:.2f}" if (vx or vy or wz) else ""), vx * k, vy * k, wz * k)
                for n, vx, vy, wz in WALKS]
    for tour in (TOUR, TOUR_FULL, TOUR_LEVEL):
      tour[:] = [(sec, vx * k, vy * k, wz * k, t, d) for sec, vx, vy, wz, t, d in tour]

  combos = [(w, l) for w in range(len(WALKS)) for l in range(len(LEANS))]
  args.video |= args.video_only
  n = 1 if args.video_only else len(combos) * args.robots
  agent_cfg = load_rl_cfg(args.task)
  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = n
  tw = env_cfg.commands["twist"]
  tw.resampling_time_range = (1e9, 1e9)
  tw.heading_command = False
  tw.ranges.heading = None
  tw.rel_standing_envs = 0.0
  tw.rel_heading_envs = 0.0
  env_cfg.commands["lean"].resampling_time_range = (1e9, 1e9)
  if args.video:
    env_cfg.viewer.width, env_cfg.viewer.height = 960, 640  # default 320x240
  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device,
                          render_mode="rgb_array" if args.video else None)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = load_runner_cls(args.task)(venv, asdict(agent_cfg), device=args.device)
  runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)
  robot = env.scene["robot"]
  twist = env.command_manager.get_term("twist")
  lean = env.command_manager.get_term("lean")
  dt = env.step_dt
  dev = args.device

  out_dir = args.checkpoint.parent / "eval"
  out_dir.mkdir(exist_ok=True)
  stem = args.checkpoint.stem
  if args.video_only:
    record_tour(env, venv, policy, twist, lean, dt, dev, out_dir / f"{stem}_lean_tour_{args.tour}.mp4",
                {"full": TOUR_FULL, "level": TOUR_LEVEL}.get(args.tour, TOUR))
    return

  # Per-env commands.
  idx = torch.arange(n) // args.robots
  vel = torch.tensor([WALKS[combos[i][0]][1:] for i in idx.tolist()], device=dev)
  tgt = torch.tensor([[math.sin(math.radians(LEANS[combos[i][1]][0])) * math.cos(math.radians(LEANS[combos[i][1]][1])),
                       math.sin(math.radians(LEANS[combos[i][1]][0])) * math.sin(math.radians(LEANS[combos[i][1]][1]))]
                      for i in idx.tolist()], device=dev)

  obs, _ = venv.reset()
  steps, settle = int(SECONDS / dt), int(SETTLE / dt)
  vsum = torch.zeros(n, 3, device=dev)
  err_sum = torch.zeros(n, device=dev)
  tilt_sum = torch.zeros(n, device=dev)
  fell = torch.zeros(n, dtype=torch.bool, device=dev)
  # Gait: per-foot contact share and stance slip, heading twist (deviation of
  # the heading from its running mean, accumulated as a sum of squares).
  sensor = env.scene["feet_ground_contact"]
  sole_ids = [robot.site_names.index(f"{f}_sole") for f in FEET]
  csum = torch.zeros(n, len(FEET), device=dev)
  slip_sum = torch.zeros(n, len(FEET), device=dev)
  steps_td = torch.zeros(n, len(FEET), device=dev)
  prev_c = None
  head = []
  cnt = 0
  for k in range(steps):
    twist.vel_command_b[:] = vel
    lean.target[:] = tgt
    with torch.no_grad():
      obs, _, dones, *_ = venv.step(policy(obs))
    fell |= dones.bool()
    if k >= settle:
      v = robot.data.root_link_lin_vel_b
      vsum += torch.stack((v[:, 0], v[:, 1], robot.data.root_link_ang_vel_b[:, 2]), dim=1)
      g = robot.data.projected_gravity_b[:, :2]
      err_sum += torch.rad2deg(torch.asin(torch.norm(g - tgt, dim=1).clamp(max=1.0)))
      tilt_sum += torch.rad2deg(torch.asin(torch.norm(g, dim=1).clamp(max=1.0)))
      c = (sensor.data.found > 0).float()
      csum += c
      slip_sum += robot.data.site_lin_vel_w[:, sole_ids, :2].norm(dim=-1) * c
      if prev_c is not None:
        steps_td += (c > prev_c).float()
      prev_c = c
      head.append(robot.data.heading_w.clone())
      cnt += 1
  vmean = (vsum / cnt).cpu()
  contact = (csum / cnt).cpu()
  slip = (slip_sum / csum.clamp(min=1)).cpu()
  step_rate = (steps_td / (cnt * dt)).cpu()
  hd = torch.stack(head)
  hd = torch.remainder(hd - hd.mean(0) + math.pi, 2 * math.pi) - math.pi
  twist_deg = torch.rad2deg(hd.std(0)).cpu()
  err = (err_sum / cnt).cpu()
  tilt = (tilt_sum / cnt).cpu()
  fell = fell.cpu()

  # Aggregate per combination (fallen robots excluded from the averages).
  ach = np.full((len(WALKS), len(LEANS)), np.nan)
  lerr = np.full_like(ach, np.nan)
  ltilt = np.full_like(ach, np.nan)
  falls = np.zeros(ach.shape, dtype=int)
  for c, (w, l) in enumerate(combos):
    sel = (idx == c)
    ok = sel & ~fell
    falls[w, l] = int((sel & fell).sum())
    if ok.sum() == 0:
      continue
    _, vx, vy, wz = WALKS[w]
    axis, cmdv = (2, wz) if wz != 0 else ((0, vx) if vx != 0 else (1, vy))
    if cmdv != 0:
      ach[w, l] = 100 * vmean[ok, axis].mean().item() / cmdv
    lerr[w, l] = err[ok].mean().item()
    ltilt[w, l] = tilt[ok].mean().item()

  R = args.robots

  def lean_label(l):
    t, d = LEANS[l]
    return "level" if t == 0 else f"{t:.0f} deg @ {d:.0f} ({DIR_NAMES.get(int(d), '')})".replace(" ()", "")

  lines = [f"# Lean eval {args.checkpoint.parent.name}/{stem}", "",
           f"{R} robots per cell, {SECONDS:.0f} s each, averages after {SETTLE:.0f} s; fallen robots excluded.",
           "Cell: speed along the commanded axis (% of command; stand: -) / lean error (deg) / falls.",
           "Lean direction: 0 nose down, 90 left side down, 180 nose up, 270 right side down.", "",
           "| lean | " + " | ".join(w[0] for w in WALKS) + " |",
           "|---|" + "---|" * len(WALKS)]
  for l in range(len(LEANS)):
    cells = []
    for w in range(len(WALKS)):
      a = "-" if np.isnan(ach[w, l]) else f"{ach[w, l]:.0f}%"
      e = "x" if np.isnan(lerr[w, l]) else f"{lerr[w, l]:.1f}"
      f = f" / {falls[w, l]}F" if falls[w, l] else ""
      cells.append(f"{a} / {e}{f}")
    lines.append(f"| {lean_label(l)} | " + " | ".join(cells) + " |")
  lines += ["", "Summary by tilt (mean over directions and walks):", "",
            "| tilt | speed % (moving walks) | lean error (deg) | actual tilt (deg) | falls |", "|---|---|---|---|---|"]
  for t in (0.0,) + TILTS:
    ls = [i for i, (tt, _) in enumerate(LEANS) if tt == t]
    a = np.nanmean(ach[1:, ls]); e = np.nanmean(lerr[:, ls]); tl = np.nanmean(ltilt[:, ls])
    lines.append(f"| {t:.0f} | {a:.0f}% | {e:.1f} | {tl:.1f} | {falls[:, ls].sum()}/{len(ls) * len(WALKS) * R} |")
  lines += ["", "Gait with a level body (fallen robots excluded): per foot (left / right / rear) "
            "share of time on the ground, steps per second, slip speed while on the ground; "
            "heading twist = std of the heading around its mean.", "",
            "| walk | ground % | steps/s | stance slip (mm/s) | heading twist (deg) |", "|---|---|---|---|---|"]
  for w in range(len(WALKS)):
    sel = (idx == combos.index((w, 0))) & ~fell
    if sel.sum() == 0:
      continue
    gp = " / ".join(f"{100 * contact[sel, f].mean():.0f}" for f in range(len(FEET)))
    sr = " / ".join(f"{step_rate[sel, f].mean():.1f}" for f in range(len(FEET)))
    sl = " / ".join(f"{1000 * slip[sel, f].mean():.0f}" for f in range(len(FEET)))
    tw_s = "-" if WALKS[w][3] != 0 else f"{twist_deg[sel].mean():.1f}"  # turning: heading changes on purpose
    lines.append(f"| {WALKS[w][0]} | {gp} | {sr} | {sl} | {tw_s} |")
  report = out_dir / f"{stem}_lean.md"
  report.write_text("\n".join(lines) + "\n")
  print("\n".join(lines))

  # Polar plots: speed % and lean error vs lean direction, per walk.
  fig, axes = plt.subplots(2, len(WALKS), figsize=(3.2 * len(WALKS), 6.8), subplot_kw={"projection": "polar"})
  th = np.radians(list(DIRS) + [DIRS[0]])
  for w, (wname, *_r) in enumerate(WALKS):
    for row, (data, label) in enumerate(((ach, "speed %"), (lerr, "lean error deg"))):
      ax = axes[row, w]
      if row == 0 and w == 0:
        ax.set_axis_off(); continue
      for t, col in zip(TILTS, ("tab:blue", "tab:red")):
        ls = [i for i, (tt, _) in enumerate(LEANS) if tt == t]
        vals = list(data[w, ls]) + [data[w, ls[0]]]
        if row == 0:
          vals = [max(0.0, v) for v in vals]  # backwards / wrong way shown as 0
        ax.plot(th, vals, "o-", color=col, ms=3, label=f"{t:.0f} deg")
      lvl = data[w, 0]
      if not np.isnan(lvl):
        ax.plot(np.linspace(0, 2 * np.pi, 60), [max(0.0, lvl) if row == 0 else lvl] * 60, "k--", lw=0.8, label="level")
      ax.set_theta_zero_location("N")
      if row == 0:
        ax.set_ylim(0, 130)
      ax.set_title(f"{wname}\n{label}", fontsize=9)
      ax.tick_params(labelsize=7)
  axes[1, 0].legend(loc="lower left", bbox_to_anchor=(-0.4, -0.35), fontsize=8)
  fig.suptitle(f"{args.checkpoint.parent.name}/{stem}: walking while leaned (0 = nose down, 90 = left down)")
  fig.tight_layout()
  png = out_dir / f"{stem}_lean.png"
  fig.savefig(png, dpi=90)
  print(f"\nreport {report}\nplot   {png}")

  if args.video:
    record_tour(env, venv, policy, twist, lean, dt, dev, out_dir / f"{stem}_lean_tour_{args.tour}.mp4",
                {"full": TOUR_FULL, "level": TOUR_LEVEL}.get(args.tour, TOUR))


def walk_label(vx, vy, wz):
  for name, a, b, c in WALKS:
    if (a, b, c) == (vx, vy, wz):
      return name
  return f"vx {vx:.2f} vy {vy:.2f} wz {wz:.2f}"


def record_tour(env, venv, policy, twist, lean, dt, dev, mp4, tour):
  """Robot 0 through the tour, with the command and measured tilt written on each frame."""
  from PIL import Image, ImageDraw
  robot = env.scene["robot"]
  obs, _ = venv.reset()
  frames = []
  total = sum(seg[0] for seg in tour)
  t_now = 0.0
  for seconds, vx, vy, wz, t, d in tour:
    v = torch.tensor([vx, vy, wz], device=dev)
    want = "level" if t == 0 else f"{t:.0f} deg toward {d:.0f} ({DIR_NAMES.get(int(d), 'diagonal')})"
    for _ in range(int(seconds / dt)):
      twist.vel_command_b[:] = v
      lean.set(t, d)
      with torch.no_grad():
        obs, *_ = venv.step(policy(obs))
      t_now += dt
      g = robot.data.projected_gravity_b[0, :2]
      tilt = math.degrees(math.asin(min(1.0, g.norm().item())))
      tdir = math.degrees(math.atan2(g[1].item(), g[0].item())) % 360
      vb = robot.data.root_link_lin_vel_b[0]
      wzm = robot.data.root_link_ang_vel_b[0, 2].item()
      im = Image.fromarray(env.render())
      dr = ImageDraw.Draw(im)
      text = (f"walk: {walk_label(vx, vy, wz)}    lean cmd: {want}\n"
              f"measured: tilt {tilt:4.1f} deg toward {tdir:3.0f}   vx {vb[0].item():+.3f} vy {vb[1].item():+.3f} wz {wzm:+.2f}\n"
              f"t {t_now:5.1f} / {total:.0f} s   (direction 0 nose down, 90 left down, 180 nose up, 270 right down)")
      dr.rectangle((0, 0, im.width, 64), fill=(0, 0, 0))
      dr.multiline_text((8, 6), text, fill=(255, 255, 255), spacing=6, font_size=15)
      frames.append(np.asarray(im))
  imageio.mimwrite(mp4, frames, fps=round(1 / dt), macro_block_size=1)
  print(f"video  {mp4}")


if __name__ == "__main__":
  main()
