"""One foot: shift the hips, lift the foot, tuck the leg in toward the body while
the foot stays off the floor, hold, unfold, put it down, unshift.

Key poses by the same planted-feet optimisation as reach_keyframes.py; played
on the servos with the sag-compensating replay of reach_ilc.py (one run,
fixed camera).

    uv run python scripts/tuck_demo.py --model .../scene.xml [--foot left] [--tuck 0.06] [--up 0.05]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import reach_ilc as R  # noqa: E402
import reach_keyframes as K  # noqa: E402


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", type=Path, required=True)
  ap.add_argument("--foot", default="left")
  ap.add_argument("--lift", type=float, default=0.03, help="first lift height (m)")
  ap.add_argument("--tuck", type=float, default=0.06, help="how far the foot moves in toward the body (m)")
  ap.add_argument("--up", type=float, default=0.05, help="foot height when tucked (m)")
  ap.add_argument("--max-tilt", type=float, default=15.0)
  ap.add_argument("--iters", type=int, default=2)
  ap.add_argument("--out", type=Path, default=Path("logs/tuck_demo"))
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  K.LIFT_Z = args.lift
  K.MAX_TILT = np.radians(args.max_tilt)
  np.random.seed(0)
  rb = K.Robot(args.model)
  f = K.FEET.index(args.foot)
  stance = [i for i in range(3) if i != f]
  x_spider = np.concatenate([rb.q0[0:3], [1e-6, 0, 0], rb.q0[7:]])
  rb.set(rb.qpos(x_spider))
  m0 = rb.margin(stance)
  p0 = rb.P0[f]
  lift_pt = p0 + np.array([0, 0, args.lift])
  inward = -np.array([*K.OUT[args.foot], 0.0])
  shift = K.path(rb, x_spider, f, stance, 12, margin_from=m0, margin_to=K.MARGIN, foot_from=p0, foot_to=p0)
  print("shift done", flush=True)
  lift = K.path(rb, shift[-1], f, stance, 6, foot_from=p0, foot_to=lift_pt)
  print("lift done", flush=True)
  # tuck: as far in (and up) as the balance allows
  best = None
  for k in (1.0, 0.75, 0.5, 0.25):
    tgt = lift_pt + k * args.tuck * inward + np.array([0, 0, k * (args.up - args.lift)])
    xt = K.solve(rb, lift[-1], f, tgt, stance, K.MARGIN, x_ref=lift[-1])
    r = K.report(rb, xt, f, stance)
    if r["margin_mm"] >= 0.8 * 1000 * K.MARGIN and r["stance_err_mm"] < 2.0 and np.linalg.norm(np.array(r["foot_xyz"]) - tgt) < 0.008:
      best = (k, tgt)
      break
  if best is None:
    raise SystemExit("no balanced tuck found")
  k, tgt = best
  tuck = K.path(rb, lift[-1], f, stance, 10, foot_from=lift_pt, foot_to=tgt)
  print(f"tuck done: {100 * k * args.tuck:.1f} cm in, foot {100 * tgt[2]:.1f} cm up", flush=True)
  seq = [("stand", [x_spider], None),
         (f"{args.foot}: shift", shift, f), (f"{args.foot}: lift", lift, f),
         (f"{args.foot}: tuck in {100 * k * args.tuck:.0f} cm", tuck, f),
         (f"{args.foot}: hold tucked", [tuck[-1]], f),
         (f"{args.foot}: unfold", tuck[::-1][1:] + [lift[-1]], f),
         (f"{args.foot}: down", lift[::-1][1:] + [shift[-1]], f),
         (f"{args.foot}: unshift", shift[::-1][1:] + [x_spider], f)]
  (args.out / "tuck_keyframes.json").write_text(json.dumps(
    {"joint_names": [rb.m.joint(j).name for j in range(1, rb.m.njnt)],
     "segments": [{"phase": n, "foot": None if ft is None else K.FEET[ft], "waypoints": [w.tolist() for w in xs]}
                  for n, xs, ft in seq]}))
  offsets = [np.zeros(rb.m.nu) for _ in seq]
  for it in range(args.iters + 1):
    last = it == args.iters
    video = args.out / f"tuck_{args.foot}.mp4" if last else None
    errs, heights, tilt = R.run(rb, seq, offsets, video=video, face_foot=False)
    print(f"run {it}: " + ", ".join(f"{n.split(': ')[1]} {1000 * h:.0f} mm" for n, ft, h in heights if ft is not None),
          f"| final tilt {tilt:.1f} deg", flush=True)
    if last:
      print(f"video {video}")
      break
    offsets = [o + e for o, e in zip(offsets, errs)]


if __name__ == "__main__":
  main()
