"""2D footstep planner for the tripod: a support triangle that rolls along a heading.

Geometry only (top view), no physics. Each step:
  1. the reference body advances stride/3 along the heading;
  2. the swing foot is the one farthest from where the nominal (SPIDER) triangle
     of the next reference body wants it;
  3. before the lift the CoM moves to the point of the two stance feet's support
     region (contact outlines: main-foot plates, rear T bar) that is nearest to
     where it is now while at least MARGIN inside it; the stance feet must stay
     reachable from their hips;
  4. the swing foot goes to its nominal place for the next reference body
     (clamped to the leg's reach);
  5. with three feet down the CoM moves to the triangle's centroid.
The CoM path zigzags across the heading; its mean follows the heading.

    uv run python scripts/tri_planner.py [--stride 0.03] [--steps 12] [--heading 0] [--out FILE.png]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull

FEET = ("left", "right", "rear")
LABEL = {0: "1", 1: "2", 2: "3"}
# SPIDER stance, trunk frame (x forward, y left), metres (robots/tripod model)
NOMINAL = np.array([[0.051, 0.103], [0.051, -0.103], [-0.114, 0.0]])
HIP = np.array([[0.018, 0.034], [0.018, -0.034], [-0.040, 0.0]])
REACH = (0.05, 0.13)            # horizontal hip-to-foot distance the leg can reach
PLATE = (0.060, 0.034)          # main foot plate, along / across the leg
TBAR = (0.012, 0.070)           # rear T bar, along / across the leg
MARGIN = 0.008                  # CoM inside the two-foot support before a lift
DIRECT = False


def rot(a):
  c, s = np.cos(a), np.sin(a)
  return np.array([[c, -s], [s, c]])


def foot_outline(f, p, yaw):
  """Contact rectangle of foot f centred at p; long side along / across the leg."""
  leg = p - (np.array([0.0, 0.0]))
  ang = yaw + np.arctan2(*(NOMINAL[f][::-1]))  # leg direction in the world (nominal)
  L, W = PLATE if f < 2 else TBAR
  corners = np.array([[sx * L / 2, sy * W / 2] for sx in (-1, 1) for sy in (-1, 1)])
  return p + corners @ rot(ang).T


def hull_margin(pt, pts):
  """Signed distance of pt inside the convex hull of pts (negative outside)."""
  h = ConvexHull(pts)
  return -max(h.equations[:, :2] @ pt + h.equations[:, 2])


def world_nominal(body, f):
  x, y, yaw = body
  return np.array([x, y]) + rot(yaw) @ NOMINAL[f]


def reachable(body, f, p):
  x, y, yaw = body
  hip = np.array([x, y]) + rot(yaw) @ HIP[f]
  r = np.linalg.norm(p - hip)
  return REACH[0] <= r <= REACH[1], r


def clamp_reach(body, f, p):
  x, y, yaw = body
  hip = np.array([x, y]) + rot(yaw) @ HIP[f]
  v = p - hip
  r = np.linalg.norm(v)
  r2 = np.clip(r, REACH[0] + 0.005, REACH[1] - 0.005)
  return hip + v * (r2 / max(r, 1e-9))


def best_shift(com, feet, stance, yaw, margin):
  """Nearest point to com that is >= margin inside the stance feet's support region
  and keeps the stance feet reachable from their hips (body follows the CoM)."""
  pts = np.vstack([foot_outline(f, feet[f], yaw) for f in stance])
  best, bd = None, 1e9
  xs = np.linspace(pts[:, 0].min(), pts[:, 0].max(), 60)
  ys = np.linspace(pts[:, 1].min(), pts[:, 1].max(), 60)
  for x in xs:
    for y in ys:
      q = np.array([x, y])
      if hull_margin(q, pts) < margin:
        continue
      body = (x, y, yaw)
      if not all(reachable(body, f, feet[f])[0] for f in stance):
        continue
      d = np.linalg.norm(q - com)
      if d < bd:
        best, bd = q, d
  return best


def plan(stride, steps, heading, margin, direct=False):
  yaw = heading
  d = np.array([np.cos(yaw), np.sin(yaw)])
  ref = np.zeros(2)
  feet = np.array([world_nominal((0, 0, yaw), f) for f in range(3)])
  com = np.zeros(2)
  log = []
  for k in range(steps):
    ref_next = ref + stride / 3 * d
    want = np.array([world_nominal((*ref_next, yaw), f) for f in range(3)])
    dist = np.linalg.norm(feet - want, axis=1)
    f = int(np.argmax(dist))
    stance = [i for i in range(3) if i != f]
    shift = best_shift(com, feet, stance, yaw, margin)
    if shift is None:
      log.append(dict(k=k, foot=f, ok=False, reason="no CoM point with the margin and reachable stance feet"))
      break
    pts = np.vstack([foot_outline(i, feet[i], yaw) for i in stance])
    m_shift = hull_margin(shift, pts)
    target = clamp_reach((*shift, yaw), f, want[f])
    feet_new = feet.copy()
    feet_new[f] = target
    centroid = feet_new.mean(axis=0)
    # CoM after the step: the triangle's centroid, kept on the reach of all feet
    all_pts = np.vstack([foot_outline(i, feet_new[i], yaw) for i in range(3)])
    m_after = hull_margin(centroid, all_pts)
    log.append(dict(k=k, foot=f, ok=True, feet_before=feet.copy(), feet_after=feet_new.copy(), com_before=com.copy(),
                    shift=shift, margin_shift=m_shift, step_len=float(np.linalg.norm(target - feet[f])),
                    centroid=centroid, margin_after=m_after, ref=ref_next.copy()))
    # direct: the CoM stays where the shift left it and goes straight to the next
    # shift point (no stop at the centroid: less trunk motion)
    feet, com, ref = feet_new, (shift if direct else centroid), ref_next
  return log


def draw(log, stride, heading, out):
  ok = [s for s in log if s["ok"]]
  n = len(ok)
  cols = min(6, n)
  rows = int(np.ceil(n / cols))
  fig = plt.figure(figsize=(3.2 * cols, 3.4 * rows + 6))
  gs = fig.add_gridspec(rows + 2, cols)
  ax = fig.add_subplot(gs[:2, :])
  d = np.array([np.cos(heading), np.sin(heading)])
  span = np.array([-0.15, stride * len(ok) / 3 + 0.15])
  ax.plot(span * d[0], span * d[1], "k--", lw=0.8, label="heading")
  cmap = plt.get_cmap("viridis")
  path = [ok[0]["com_before"]]
  for s in ok:
    c = cmap(s["k"] / max(1, n - 1))
    tri = np.vstack([s["feet_after"], s["feet_after"][:1]])
    ax.plot(tri[:, 0], tri[:, 1], "-", color=c, lw=1, alpha=0.7)
    a, b = s["feet_before"][s["foot"]], s["feet_after"][s["foot"]]
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color=c, lw=1.2))
    path += [s["shift"]] if DIRECT else [s["shift"], s["centroid"]]
  path = np.array(path)
  ax.plot(path[:, 0], path[:, 1], "r.-", lw=1.5, ms=5,
          label="CoM: shift point before each lift" + ("" if DIRECT else ", centroid after"))
  for f in range(3):
    p = ok[-1]["feet_after"][f]
    ax.text(*p, LABEL[f], fontsize=11, ha="center", va="center", bbox=dict(boxstyle="circle", fc="gold"))
  ax.set_aspect("equal")
  ax.set_title(f"rolling support triangle: {n} steps, stride {100 * stride:.0f} cm (1 = left, 2 = right, 3 = tail)")
  ax.legend(loc="upper left", fontsize=8)
  for i, s in enumerate(ok):
    a2 = fig.add_subplot(gs[2 + i // cols, i % cols])
    fb, fa, f = s["feet_before"], s["feet_after"], s["foot"]
    stance = [j for j in range(3) if j != f]
    for j in range(3):
      o = foot_outline(j, fb[j], heading)
      hh = ConvexHull(o)
      a2.fill(o[hh.vertices, 0], o[hh.vertices, 1], color="0.75" if j == f else "0.45")
      a2.text(*fb[j], LABEL[j], fontsize=8, ha="center", va="center", color="w")
    sp = np.vstack([foot_outline(j, fb[j], heading) for j in stance])
    hh = ConvexHull(sp)
    a2.fill(sp[hh.vertices, 0], sp[hh.vertices, 1], color="tab:green", alpha=0.25)
    a2.plot(*s["com_before"], "ko", ms=4)
    a2.plot(*s["shift"], "ro", ms=5)
    a2.annotate("", xy=s["shift"], xytext=s["com_before"], arrowprops=dict(arrowstyle="->", color="r"))
    a2.annotate("", xy=fa[f], xytext=fb[f], arrowprops=dict(arrowstyle="->", color="b", lw=1.5))
    o = foot_outline(f, fa[f], heading)
    hh = ConvexHull(o)
    a2.fill(o[hh.vertices, 0], o[hh.vertices, 1], color="tab:blue", alpha=0.5)
    a2.set_aspect("equal")
    a2.set_xlim(fb[:, 0].min() - 0.06, fb[:, 0].max() + 0.06)
    a2.set_ylim(-0.17, 0.17)
    a2.set_title(f"step {s['k'] + 1}: foot {LABEL[f]}, shift {1000 * np.linalg.norm(s['shift'] - s['com_before']):.0f} mm\n"
                 f"margin {1000 * s['margin_shift']:.0f} mm, step {1000 * s['step_len']:.0f} mm", fontsize=8)
    a2.tick_params(labelsize=6)
  fig.tight_layout()
  fig.savefig(out, dpi=90)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--stride", type=float, default=0.03)
  ap.add_argument("--steps", type=int, default=12)
  ap.add_argument("--heading", type=float, default=0.0, help="deg")
  ap.add_argument("--margin", type=float, default=MARGIN)
  ap.add_argument("--out", type=Path, default=Path("logs/tri_planner.png"))
  ap.add_argument("--direct", action="store_true", help="CoM goes shift point to shift point (no centroid stop)")
  args = ap.parse_args()
  args.out.parent.mkdir(parents=True, exist_ok=True)
  global DIRECT
  DIRECT = args.direct
  log = plan(args.stride, args.steps, np.radians(args.heading), args.margin, args.direct)
  for s in log:
    if not s["ok"]:
      print(f"step {s['k'] + 1}: foot {LABEL[s['foot']]}: {s['reason']}")
      continue
    print(f"step {s['k'] + 1:2d}: foot {LABEL[s['foot']]}  CoM shift {1000 * np.linalg.norm(s['shift'] - s['com_before']):3.0f} mm "
          f"(margin {1000 * s['margin_shift']:+3.0f} mm)  step {1000 * s['step_len']:3.0f} mm  "
          f"centroid ({1000 * s['centroid'][0]:+4.0f}, {1000 * s['centroid'][1]:+4.0f}) mm, margin after {1000 * s['margin_after']:+3.0f} mm")
  draw(log, args.stride, np.radians(args.heading), args.out)
  print(f"figure {args.out}")


if __name__ == "__main__":
  main()
