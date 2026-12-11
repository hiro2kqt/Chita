"""One foot: shift the hips, lift the foot, then raise the thigh and bend the knee
(a high-knee pose: knee up, shank hanging about vertical, foot under the knee
and off the floor), hold, lower, put the foot down, unshift.

Same planted-feet optimisation and servo replay as tuck_demo.py; the knee pose
maximises the knee height instead of hitting a foot point.

    uv run python scripts/knee_demo.py --model .../scene.xml [--foot left]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
import reach_ilc as R  # noqa: E402
import reach_keyframes as K  # noqa: E402


LOCK = None  # (joint columns in x, values) held fixed: the stance legs' fold joints
HOLD_Z = None  # trunk height held (m), or None


def knee_solve(rb, x_init, f, stance, knee_z, foot_min=0.03, x_ref=None, maximize=False):
  """Stance feet planted and flat, CoM inside their support, knee at knee_z (or as high
  as possible), shank vertical, lifted foot level and at least foot_min up."""
  foot = K.FEET[f]
  shank = rb.m.body(f"{foot}_shank").id
  x_ref = x_init if x_ref is None else x_ref

  def cost(x):
    rb.set(rb.qpos(x))
    P = rb.soles()
    c = 3000 * np.sum((P[stance] - rb.P0[stance]) ** 2)
    for i in stance:
      c += 3000 * np.sum(rb.corners(i)[:, 2] ** 2)
    m = rb.margin(stance)
    c += 3000 * max(0.0, K.MARGIN - m) ** 2
    c += 50 * max(0.0, np.linalg.norm(x[3:6]) - K.MAX_TILT) ** 2
    c += 3000 * max(0.0, K.MIN_Z - x[2]) ** 2
    z = rb.corners(f)[:, 2]
    c += 3000 * np.sum(np.clip(foot_min - z, 0, None) ** 2)            # foot clear
    c += 300 * np.var(z)                                               # foot level
    zax = rb.d.xmat[shank].reshape(3, 3)[:, 2]
    c += 0.5 * (1.0 - zax[2]) ** 2                                     # shank vertical
    kz = rb.d.xpos[shank][2]
    c += (-2.0 * kz) if maximize else 3000 * (kz - knee_z) ** 2
    c += 200e-3 * np.sum((x[6:] - x_ref[6:]) ** 2) if not maximize else 0.0
    if LOCK is not None:
      c += 3000 * np.sum((x[LOCK[0]] - LOCK[1]) ** 2)
    if HOLD_Z is not None:
      c += 3000 * (x[2] - HOLD_Z) ** 2
    return c

  bounds = [(None, None)] * 3 + [(-0.6, 0.6)] * 3 + list(zip(rb.lo, rb.hi))
  best = None
  for k in range(3 if maximize else 1):
    x0 = x_init.copy()
    if k:
      x0[6:] = np.clip(x0[6:] + np.random.randn(rb.nj) * 0.15, rb.lo, rb.hi)
    r = minimize(cost, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 4000})
    if best is None or r.fun < best.fun:
      best = r
  return best.x


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", type=Path, required=True)
  ap.add_argument("--foot", default="left")
  ap.add_argument("--lift", type=float, default=0.03)
  ap.add_argument("--max-tilt", type=float, default=15.0)
  ap.add_argument("--iters", type=int, default=2)
  ap.add_argument("--out", type=Path, default=Path("logs/knee_demo"))
  ap.add_argument("--camera", choices=("default", "stance"), default="default",
                  help="stance: fixed camera on the side of the two stance feet")
  ap.add_argument("--hold-height", action="store_true", help="trunk keeps its standing height (stance legs free)")
  ap.add_argument("--lock-stance", action="store_true",
                  help="stance legs keep their fold (hip pitch, knee, ankle); trunk keeps its standing height")
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  K.LIFT_Z = args.lift
  K.MAX_TILT = np.radians(args.max_tilt)
  np.random.seed(0)
  rb = K.Robot(args.model)
  f = K.FEET.index(args.foot)
  stance = [i for i in range(3) if i != f]
  shank = rb.m.body(f"{args.foot}_shank").id
  x_spider = np.concatenate([rb.q0[0:3], [1e-6, 0, 0], rb.q0[7:]])
  rb.set(rb.qpos(x_spider))
  m0 = rb.margin(stance)
  p0 = rb.P0[f]
  lift_pt = p0 + np.array([0, 0, args.lift])
  shift = K.path(rb, x_spider, f, stance, 12, margin_from=m0, margin_to=K.MARGIN, foot_from=p0, foot_to=p0)
  lift = K.path(rb, shift[-1], f, stance, 6, foot_from=p0, foot_to=lift_pt)
  if args.lock_stance:
    global LOCK, HOLD_Z
    names = [rb.m.joint(j).name for j in range(1, rb.m.njnt)]
    cols = [6 + i for i, n in enumerate(names)
            if n.split("_")[0] in [K.FEET[s] for s in stance] and n.split("_", 1)[1] in ("hip_pitch", "knee", "ankle_pitch")]
    LOCK = (np.array(cols), x_spider[cols].copy())
    HOLD_Z = float(x_spider[2])
    print("locked:", [names[c - 6] for c in cols], f"trunk height {1000 * HOLD_Z:.0f} mm", flush=True)
  if args.hold_height and not args.lock_stance:
    globals()["HOLD_Z"] = float(x_spider[2])
  rb.set(rb.qpos(lift[-1]))
  kz0 = rb.d.xpos[shank][2]
  xk = knee_solve(rb, lift[-1], f, stance, None, maximize=True)
  rb.set(rb.qpos(xk))
  kz1 = rb.d.xpos[shank][2]
  r = K.report(rb, xk, f, stance)
  zax = rb.d.xmat[shank].reshape(3, 3)[:, 2]
  locked_err = 0.0 if LOCK is None else float(np.degrees(np.abs(xk[LOCK[0]] - LOCK[1]).max()))
  print(f"locked joints max change {locked_err:.1f} deg, trunk height {1000 * xk[2]:.0f} mm", flush=True)
  print(f"knee pose: knee {1000 * kz0:.0f} -> {1000 * kz1:.0f} mm up, shank {np.degrees(np.arccos(np.clip(zax[2], -1, 1))):.0f} deg "
        f"from vertical, foot lowest {1000 * rb.corners(f)[:, 2].min():.0f} mm, CoM margin {r['margin_mm']:+.1f} mm, "
        f"tilt {r['tilt_deg']:.0f} deg", flush=True)
  raise_ = []
  x = lift[-1]
  for i in range(1, 11):  # knee height ramped from the lift pose to the high-knee pose
    x = knee_solve(rb, x, f, stance, kz0 + i / 10 * (kz1 - kz0), x_ref=x)
    raise_.append(x)
  raise_[-1] = xk
  seq = [("stand", [x_spider], None),
         (f"{args.foot}: shift", shift, f), (f"{args.foot}: lift", lift, f),
         (f"{args.foot}: knee up", raise_, f), (f"{args.foot}: hold", [xk], f),
         (f"{args.foot}: knee down", raise_[::-1][1:] + [lift[-1]], f),
         (f"{args.foot}: down", lift[::-1][1:] + [shift[-1]], f),
         (f"{args.foot}: unshift", shift[::-1][1:] + [x_spider], f)]
  offsets = [np.zeros(rb.m.nu) for _ in seq]
  for it in range(args.iters + 1):
    last = it == args.iters
    video = args.out / f"knee_{args.foot}.mp4" if last else None
    az = 150.0
    if args.camera == "stance":  # outside the two stance feet, looking at the robot
      v = np.sum([np.array(K.OUT[K.FEET[i]]) for i in stance], axis=0)
      az = float(np.degrees(np.arctan2(v[1], v[0]))) + 180.0
    errs, heights, tilt = R.run(rb, seq, offsets, video=video, face_foot=False, azimuth=az)
    print(f"run {it}: " + ", ".join(f"{n.split(': ')[1]} {1000 * h:.0f} mm" for n, ft, h in heights if ft is not None),
          f"| final tilt {tilt:.1f} deg", flush=True)
    if last:
      print(f"video {video}")
      break
    offsets = [o + e for o, e in zip(offsets, errs)]


if __name__ == "__main__":
  main()
