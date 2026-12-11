"""Best static two-foot balance per lifted foot, for a robot model: margins and pictures.

For each foot (left, right, rear), with the other two feet held where SPIDER
puts them (and flat), the named foot 3 cm up, trunk tilt <= limit and >= 8.5 cm
up: maximise how far the whole-body CoM sits inside the support polygon of the
two stance feet. Prints the margin; renders each pose with the support polygon
(green) and the CoM's ground projection (red).

    uv run python scripts/foot_poses.py --model PATH/scene.xml [--tilts 10,20] [--out DIR]
"""

import argparse
import sys
from pathlib import Path

import imageio
import mujoco
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
import reach_keyframes as K  # noqa: E402


def best_pose(rb, f, tilt_deg):
  st = [i for i in range(3) if i != f]
  target = rb.P0[f] + np.array([0, 0, K.LIFT_Z])
  x0 = np.concatenate([rb.q0[0:3], [1e-6, 0, 0], rb.q0[7:]])
  K.MAX_TILT = np.radians(tilt_deg)
  x = K.solve(rb, x0, f, target, st, 0.0, maximize=True, restarts=3)
  bounds = [(None, None)] * 3 + [(-0.6, 0.6)] * 3 + list(zip(rb.lo, rb.hi))

  def cost(x):
    rb.set(rb.qpos(x))
    P = rb.soles()
    c = 3000 * np.sum((P[st] - rb.P0[st]) ** 2) + 3000 * np.sum((P[f] - target) ** 2)
    for i in st:
      c += 3000 * np.sum(rb.corners(i)[:, 2] ** 2)
    c += 50 * max(0, np.linalg.norm(x[3:6]) - K.MAX_TILT) ** 2 + 3000 * max(0, K.MIN_Z - x[2]) ** 2
    return c - 20 * rb.margin(st)

  for _ in range(2):
    x = minimize(cost, x, method="L-BFGS-B", bounds=bounds, options={"maxiter": 6000}).x
  return x, K.report(rb, x, f, st)


def render(rb, x, f, png, title):
  from PIL import Image, ImageDraw
  st = [i for i in range(3) if i != f]
  rb.set(rb.qpos(x))
  mujoco.mj_forward(rb.m, rb.d)
  r = mujoco.Renderer(rb.m, 480, 640)
  cam = mujoco.MjvCamera()
  cam.lookat[:] = rb.com() * np.array([1, 1, 0]) + np.array([0, 0, 0.05])
  cam.distance, cam.azimuth, cam.elevation = 0.55, 150, -55
  r.update_scene(rb.d, cam)
  scn = r.scene
  from scipy.spatial import ConvexHull
  pts = np.vstack([rb.contact_points(i) for i in st])
  hull = pts[ConvexHull(pts).vertices] if len(pts) >= 3 else pts
  for a, b in zip(hull, np.roll(hull, -1, axis=0)):
    if scn.ngeom >= scn.maxgeom:
      break
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.array([0.1, 0.9, 0.2, 1], np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0015, np.array([*a, 0.001]), np.array([*b, 0.001]))
    scn.ngeom += 1
  c = rb.com()
  g = scn.geoms[scn.ngeom]
  mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.006, 0, 0]), np.array([c[0], c[1], 0.002]),
                      np.eye(3).flatten(), np.array([0.95, 0.1, 0.1, 1], np.float32))
  scn.ngeom += 1
  im = Image.fromarray(r.render())
  dr = ImageDraw.Draw(im)
  dr.rectangle((0, 0, im.width, 26), fill=(0, 0, 0))
  dr.text((8, 5), title, fill=(255, 255, 255), font_size=14)
  im.save(png)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", type=Path, default=K.MODEL)
  ap.add_argument("--tilts", default="10,20")
  ap.add_argument("--out", type=Path, default=Path("logs/foot_poses"))
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  np.random.seed(0)
  rb = K.Robot(args.model)
  tag = args.model.parent.name
  pngs = []
  for f, foot in enumerate(K.FEET):
    for t in [float(v) for v in args.tilts.split(",")]:
      x, r = best_pose(rb, f, t)
      extra = ""
      if "rear_foot_yaw" in [rb.m.joint(j).name for j in range(rb.m.njnt)]:
        extra = f", T bar yaw {np.degrees(x[6 + rb.m.joint('rear_foot_yaw').id - 1]):+.0f} deg"
      title = (f"{tag}: lift {foot} foot, trunk tilt <= {t:.0f} deg: CoM {r['margin_mm']:+.1f} mm inside "
               f"(stance err {r['stance_err_mm']:.1f} mm{extra})")
      print(title)
      png = args.out / f"{tag}_lift_{foot}_tilt{t:.0f}.png"
      render(rb, x, f, png, title)
      pngs.append(png)
  # one contact sheet
  ims = [imageio.imread(p) for p in pngs]
  cols = len(args.tilts.split(","))
  rows = [np.hstack(ims[i:i + cols]) for i in range(0, len(ims), cols)]
  sheet = args.out / f"{tag}_sheet.png"
  imageio.imwrite(sheet, np.vstack(rows))
  print(f"sheet {sheet}")


if __name__ == "__main__":
  main()
