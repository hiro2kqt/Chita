"""Render a side-by-side gallery of MuJoCo robot models (headless).

Each model is posed at its first keyframe (if any), then rendered from a
3/4 front view with a camera fitted to the model's extent.

Usage:
    MUJOCO_GL=egl python scripts/render_gallery.py OUT.png MODEL.xml [MODEL.xml ...]
"""

import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

W, H = 480, 480


def render(xml_path: Path) -> np.ndarray:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    # Fit the camera to the robot bodies only (skip the world body / floor).
    pos = data.xpos[1:]
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    center = (lo + hi) / 2
    size = max(float(np.max(hi - lo)), 0.1)

    cam = mujoco.MjvCamera()
    cam.lookat[:] = center
    cam.distance = 2.2 * size
    cam.azimuth = 135
    cam.elevation = -15

    with mujoco.Renderer(model, H, W) as renderer:
        renderer.update_scene(data, camera=cam)
        return renderer.render()


def main() -> None:
    out, models = sys.argv[1], [Path(p) for p in sys.argv[2:]]
    tiles = []
    for p in models:
        img = Image.fromarray(render(p))
        # Label each tile with the robot's folder name.
        ImageDraw.Draw(img).text((10, 10), p.parent.name, fill=(255, 255, 255))
        tiles.append(np.asarray(img))
    Image.fromarray(np.concatenate(tiles, axis=1)).save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
