#!/usr/bin/env python3
"""Render every keyframe of models/tripod from 3 angles -> media/tripod_poses.png."""
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def main(out=ROOT / "media/tripod_poses.png"):
    m = mujoco.MjModel.from_xml_path(str(ROOT / "models/tripod/scene.xml"))
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 400, 400)
    cam = mujoco.MjvCamera()
    rows = []
    for k in range(m.nkey):
        mujoco.mj_resetDataKeyframe(m, d, k)
        mujoco.mj_forward(m, d)
        row = []
        for az, el in ((90, -5), (140, -25), (180, -8)):
            com = d.subtree_com[1]
            cam.lookat[:] = [com[0], com[1], com[2] * 0.8]
            cam.distance, cam.azimuth, cam.elevation = 0.25 + 1.6 * com[2], az, el
            r.update_scene(d, cam)
            row.append(r.render())
        rows.append(np.hstack(row))
    Image.fromarray(np.vstack(rows)).save(out)
    print(f"wrote {out} ({m.nkey} poses: {', '.join(m.key(k).name for k in range(m.nkey))})")


if __name__ == "__main__":
    main(*sys.argv[1:])
