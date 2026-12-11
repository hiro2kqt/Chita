"""A slow statically balanced crawl built from the reach primitives.

Per foot, in turn: shift the hips over the other two feet, lift the foot and
curl the leg up (knee raised), extend it forward and step down a stride ahead,
then move the whole trunk forward with all three feet planted. Feet order
rear, left, right; a few cycles. Key poses by the planted-feet optimisation of
reach_keyframes.py (the stance feet are wherever the last steps put them);
played on the servos with the sag-compensating replay of reach_ilc.py, one run,
fixed camera that follows the trunk.

    uv run python scripts/step_demo.py --model .../scene.xml [--stride 0.03] [--cycles 2]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
import knee_demo as KD  # noqa: E402
import reach_ilc as R  # noqa: E402
import reach_keyframes as K  # noqa: E402

ORDER = ("rear", "left", "right")


def body_path(rb, x_from, feet_xyz, delta_xy, steps, hold_yaw=False):
  """All feet planted at feet_xyz (and flat); trunk xy moved by delta_xy, height held."""
  xs, x = [], x_from
  start = x_from[:2].copy()
  z0 = x_from[2]
  bounds = [(None, None)] * 3 + [(-0.6, 0.6)] * 3 + list(zip(rb.lo, rb.hi))
  for i in range(1, steps + 1):
    tgt = start + i / steps * np.asarray(delta_xy)
    ref = x.copy()

    def cost(v):
      rb.set(rb.qpos(v))
      P = rb.soles()
      c = 3000 * np.sum((P - feet_xyz) ** 2)
      for f in range(3):
        c += 3000 * np.sum(rb.corners(f)[:, 2] ** 2)
      c += 3000 * np.sum((v[:2] - tgt) ** 2) + 3000 * (v[2] - z0) ** 2
      c += 50 * max(0.0, np.linalg.norm(v[3:6]) - K.MAX_TILT) ** 2
      c += 200e-3 * np.sum((v[6:] - ref[6:]) ** 2)
      if hold_yaw:  # turn the trunk back toward the travel heading (yaw 0)
        c += 20.0 * v[5] ** 2
      return c

    x = minimize(cost, x, method="L-BFGS-B", bounds=bounds, options={"maxiter": 4000}).x
    xs.append(x)
  return xs


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", type=Path, required=True)
  ap.add_argument("--stride", type=float, default=0.03)
  ap.add_argument("--cycles", type=int, default=2)
  ap.add_argument("--lift", type=float, default=0.03)
  ap.add_argument("--curl", type=float, default=0.03, help="extra knee height when curling (m)")
  ap.add_argument("--max-tilt", type=float, default=15.0)
  ap.add_argument("--iters", type=int, default=2)
  ap.add_argument("--out", type=Path, default=Path("logs/step_demo"))
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  K.LIFT_Z = args.lift
  K.MAX_TILT = np.radians(args.max_tilt)
  np.random.seed(0)
  rb = K.Robot(args.model)
  fwd = np.array([1.0, 0.0, 0.0])
  x = np.concatenate([rb.q0[0:3], [1e-6, 0, 0], rb.q0[7:]])
  P = rb.P0.copy()                          # current sole positions (world)
  seq = [("stand", [x], None)]
  for cyc in range(args.cycles):
    for foot in ORDER:
      f = K.FEET.index(foot)
      stance = [i for i in range(3) if i != f]
      rb.P0 = P.copy()                      # K.solve keeps the stance feet at rb.P0
      rb.set(rb.qpos(x))
      m0 = rb.margin(stance)
      shift = K.path(rb, x, f, stance, 10, margin_from=m0, margin_to=K.MARGIN, foot_from=P[f], foot_to=P[f])
      up = P[f] + np.array([0, 0, args.lift])
      lift = K.path(rb, shift[-1], f, stance, 5, foot_from=P[f], foot_to=up)
      # curl: knee up by args.curl
      shank = rb.m.body(f"{foot}_shank").id
      rb.set(rb.qpos(lift[-1]))
      kz0 = rb.d.xpos[shank][2]
      curl, xc = [], lift[-1]
      for i in range(1, 6):
        xc = KD.knee_solve(rb, xc, f, stance, kz0 + i / 5 * args.curl, foot_min=args.lift - 0.005, x_ref=xc)
        curl.append(xc)
      rb.set(rb.qpos(curl[-1]))
      pc = rb.soles()[f]
      new = P[f] + args.stride * fwd
      ext = K.path(rb, curl[-1], f, stance, 8, foot_from=pc, foot_to=new + np.array([0, 0, args.lift]))
      place = K.path(rb, ext[-1], f, stance, 5, foot_from=new + np.array([0, 0, args.lift]), foot_to=new)
      rb.set(rb.qpos(place[-1]))
      P[f] = rb.soles()[f]
      P[f][2] = rb.P0[f][2]
      rb.P0 = P.copy()
      lean = body_path(rb, place[-1], P, args.stride / 3 * fwd[:2], 6)
      x = lean[-1]
      tag = f"c{cyc + 1} {foot}"
      seq += [(f"{foot}: shift ({tag})", shift, f), (f"{foot}: lift ({tag})", lift, f),
              (f"{foot}: curl ({tag})", curl, f), (f"{foot}: extend ({tag})", ext, f),
              (f"{foot}: step down ({tag})", place, f), (f"{foot}: lean forward ({tag})", lean, None)]
      print(f"cycle {cyc + 1} {foot}: stepped {100 * args.stride:.1f} cm, trunk x {1000 * x[0]:.0f} mm", flush=True)
  rb.P0 = K.Robot(args.model).P0  # the replay starts from the SPIDER stance
  offsets = [np.zeros(rb.m.nu) for _ in seq]
  for it in range(args.iters + 1):
    last = it == args.iters
    video = args.out / "step.mp4" if last else None
    errs, heights, tilt = R.run(rb, seq, offsets, video=video, face_foot=False, azimuth=120.0)
    ups = [(n, h) for n, ft, h in heights if ft is not None and any(k in n for k in ("lift", "curl", "extend"))]
    trunk = rb.d.xpos[rb.m.body("trunk_base").id]
    print(f"run {it}: trunk moved {1000 * trunk[0]:.0f} mm forward, final tilt {tilt:.1f} deg; foot heights (mm): "
          + ", ".join(f"{n.split(': ')[1].split(' (')[0]} {1000 * h:.0f}" for n, h in ups), flush=True)
    if last:
      print(f"video {video}")
      break
    offsets = [o + e for o, e in zip(offsets, errs)]


if __name__ == "__main__":
  main()
