"""Replay reach key poses with servo-sag compensation learned by repetition (ILC).

The key poses from reach_keyframes.py assume the servos hold their angles.
Under load the position servos sag (kp ~3 Nm/rad, so 0.2-0.3 Nm is ~0.1 rad),
the trunk sinks toward the foot that should lift, and that foot never leaves
the floor. Here the sequence is played several times; after each run the
joint error at the end of every segment (target minus measured) is added to
that segment's commands, ramping in over the segment. Prints, per run, how
high the named foot got in its lift / reach / lift-back segments.

    uv run python scripts/reach_ilc.py --model .../t_foot/scene.xml --json .../reach_keyframes.json \
        [--feet left] [--iters 5] [--out DIR]
"""

import argparse
import json
import sys
from pathlib import Path

import imageio
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import reach_keyframes as K  # noqa: E402

UP = ("lift", "reach", "lift back", "return")  # segment kinds where the named foot should be up


def kind(name):
  part = name.split(": ", 1)[-1]
  for k in ("lift back", "lift", "reach", "return"):
    if part.startswith(k):
      return k
  return part


def run(rb, seq, offsets, seconds=1.5, hold=0.3, video=None, face_foot=True, azimuth=150.0):
  m, d = rb.m, rb.d
  jidx = {m.joint(j).name: j - 1 for j in range(1, m.njnt)}
  act_j = [jidx[m.actuator(a).name] for a in range(m.nu)]
  ctrl_of = lambda x: np.array([x[6 + j] for j in act_j])
  mujoco.mj_resetData(m, d)
  d.qpos[:] = rb.q0
  d.qpos[2] += 0.003
  d.ctrl[:] = ctrl_of(seq[0][1][-1])
  mujoco.mj_forward(m, d)
  sub = int(round(1 / (50 * m.opt.timestep)))
  for _ in range(100):  # settle
    for _ in range(sub):
      mujoco.mj_step(m, d)
  prev = ctrl_of(seq[0][1][-1]) + offsets[0]
  errs, heights, frames = [], [], []
  if video:
    from PIL import Image, ImageDraw
    r = mujoco.Renderer(m, 480, 640)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 0.6, -30, azimuth
  trunk = m.body("trunk_base").id
  for si, (name, xs, foot) in enumerate(seq):
    # waypoints plus this segment's offset, ramped in from the previous segment's
    ramp = np.linspace(offsets[si - 1] if si else offsets[0], offsets[si], len(xs) + 1)[1:]
    pts = np.vstack([prev, np.array([ctrl_of(x) for x in xs]) + ramp])
    n = int((seconds + hold) * 50)
    hmax = 0.0
    for k in range(n):
      s = min(1.0, k / (seconds * 50))
      s = s * s * (3 - 2 * s)
      u = s * (len(pts) - 1)
      i0 = min(int(u), len(pts) - 2)
      d.ctrl[:] = pts[i0] + (u - i0) * (pts[i0 + 1] - pts[i0])
      for _ in range(sub):
        mujoco.mj_step(m, d)
      if foot is not None:
        hmax = max(hmax, rb.corners(foot)[:, 2].min())
      if video:
        if face_foot and foot is not None:
          ox, oy = K.OUT[K.FEET[foot]]
          cam.azimuth = np.degrees(np.arctan2(oy, ox)) + 180.0
        cam.lookat[:] = d.xpos[trunk]
        r.update_scene(d, cam)
        im = Image.fromarray(r.render())
        dr = ImageDraw.Draw(im)
        z = rb.corners(foot)[:, 2].min() if foot is not None else 0.0
        dr.rectangle((0, 0, im.width, 30), fill=(0, 0, 0))
        dr.text((8, 7), f"{name}   foot lowest point {1000 * z:5.1f} mm", fill=(255, 255, 255), font_size=15)
        frames.append(np.asarray(im))
    target = ctrl_of(xs[-1])
    actual = np.array([d.qpos[7 + j] for j in act_j])
    errs.append(target - actual)
    heights.append((name, foot, hmax))
    prev = pts[-1]
  if video:
    imageio.mimwrite(video, frames, fps=50, macro_block_size=1)
  zt = rb.m.body("trunk_base").id
  return errs, heights, float(np.degrees(np.arccos(np.clip(d.xmat[zt][8], -1, 1))))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", type=Path, required=True)
  ap.add_argument("--json", type=Path, nargs="+", required=True,
                  help="one or more reach_keyframes.json; segments are played in the given order")
  ap.add_argument("--feet", default="left,right,rear")
  ap.add_argument("--iters", type=int, default=5)
  ap.add_argument("--gain", type=float, default=1.0)
  ap.add_argument("--out", type=Path, default=Path("logs/reach_ilc"))
  ap.add_argument("--fixed-camera", action="store_true", help="one camera angle for the whole video")
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  rb = K.Robot(args.model)
  keep = [K.FEET.index(f) for f in args.feet.split(",")]
  seq = []
  for i, path in enumerate(args.json):
    rows = json.loads(path.read_text())["segments"]
    if i:  # the next file's opening "stand" repeats the previous file's last pose
      rows = [r for r in rows if r["foot"] is not None]
    seq += [(r["phase"], [np.array(w) for w in r["waypoints"]], None if r["foot"] is None else K.FEET.index(r["foot"]))
            for r in rows]
  seq = [s for s in seq if s[2] is None or s[2] in keep]
  offsets = [np.zeros(rb.m.nu) for _ in seq]
  for it in range(args.iters + 1):
    last = it == args.iters
    video = args.out / f"ilc_{'_'.join(args.feet.split(','))}.mp4" if last else None
    errs, heights, tilt = run(rb, seq, offsets, video=video, face_foot=not args.fixed_camera)
    ups = [(n, h) for n, f, h in heights if f is not None and kind(n) in UP]
    rms = np.sqrt(np.mean([np.mean(e ** 2) for e in errs]))
    print(f"run {it}: joint error rms {rms:.3f} rad, final tilt {tilt:4.1f} deg; foot height in up segments (mm): "
          + ", ".join(f"{n.split(': ')[1][:12]} {1000 * h:.0f}" for n, h in ups), flush=True)
    if last:
      print(f"video {video}")
      break
    offsets = [o + args.gain * e for o, e in zip(offsets, errs)]


if __name__ == "__main__":
  main()
