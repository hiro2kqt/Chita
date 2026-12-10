#!/usr/bin/env python3
"""Render the tripod with every actuated joint marked -> media/tripod_joints.png.

Each joint gets a dot at its anchor, an arrow along its rotation axis, and a
label. Colour = axis type: yaw (vertical) red, roll green, pitch/knee/ankle blue.
Panels: STAND (front-left 3/4) and SPIDER (top 3/4).
"""

import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
W = H = 800
COL = {"hip_yaw": (230, 40, 40), "hip_roll": (30, 170, 60)}
PITCH_COL = (30, 90, 230)
SHORT = {"hip_yaw": "hip yaw", "hip_roll": "hip roll", "hip_pitch": "hip pitch",
         "knee": "knee", "ankle_pitch": "ankle"}
LIMB = {"left": "L", "right": "R", "rear": "Tail"}


def font(size):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def projector(scene, fovy_deg):
    """Pinhole projection matching MuJoCo's free camera (vertical fovy)."""
    c = scene.camera[0]
    pos, fwd, up = np.array(c.pos), np.array(c.forward), np.array(c.up)
    right = np.cross(fwd, up)
    f = (H / 2) / np.tan(np.radians(fovy_deg) / 2)

    def proj(p):
        v = np.asarray(p) - pos
        z = v @ fwd
        return np.array([W / 2 + f * (v @ right) / z, H / 2 - f * (v @ up) / z])
    return proj


def panel(m, d, key, az, el, dist, title, limbs, lookat_body=None, side="right", types=None):
    """Render one pose; mark only joints of `limbs`, labels in a side column."""
    mujoco.mj_resetDataKeyframe(m, d, m.key(key).id)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    target = d.xpos[m.body(lookat_body).id] if lookat_body else d.subtree_com[1] - [0.01, 0, 0.035]
    cam.lookat[:] = target
    cam.distance, cam.azimuth, cam.elevation = dist, az, el
    r.update_scene(d, cam)
    img = Image.fromarray(r.render()).convert("RGBA")
    img = Image.blend(img, Image.new("RGBA", img.size, (255, 255, 255, 255)), 0.3)
    proj = projector(r.scene, m.vis.global_.fovy)
    draw = ImageDraw.Draw(img)
    f_lab, f_title = font(24), font(30)

    marks = []
    for jid in range(1, m.njnt):  # skip the free joint
        limb, jtype = m.joint(jid).name.split("_", 1)
        if limb not in limbs or (types and jtype not in types):
            continue
        a = d.xanchor[jid]
        marks.append((proj(a), proj(a - 0.015 * d.xaxis[jid]), proj(a + 0.03 * d.xaxis[jid]),
                      COL.get(jtype, PITCH_COL), f"{LIMB[limb]} {SHORT[jtype]}"))

    # Labels in a column, ordered by marker height, evenly spread.
    marks.sort(key=lambda t: t[0][1])
    n = len(marks)
    top, bottom = 90, H - 60
    step = min(60, (bottom - top) / max(n, 1))
    y0 = max(top, min(np.mean([mk[0][1] for mk in marks]) - step * (n - 1) / 2, bottom - step * (n - 1)))
    for i, (p0, pm, p1, col, text) in enumerate(marks):
        tw = draw.textlength(text, font=f_lab)
        y = y0 + i * step
        x = W - tw - 30 if side == "right" else 30
        end = (x - 6, y + 14) if side == "right" else (x + tw + 6, y + 14)
        draw.line([tuple(p0), end], fill=col + (255,), width=2)
        draw.line([tuple(pm), tuple(p1)], fill=col + (255,), width=6)
        draw.ellipse([p0[0] - 10, p0[1] - 10, p0[0] + 10, p0[1] + 10], fill=col + (255,),
                     outline=(0, 0, 0, 255), width=2)
        draw.rectangle([x - 6, y - 3, x + tw + 6, y + 31], fill=(255, 255, 255, 240),
                       outline=col + (255,), width=3)
        draw.text((x, y), text, font=f_lab, fill=(0, 0, 0, 255))
    draw.rectangle([0, 0, W, 60], fill=(255, 255, 255, 220))
    draw.text((20, 14), title, font=f_title, fill=(0, 0, 0, 255))
    return img


LEGEND = [((230, 40, 40), "yaw: vertical axis"), ((30, 170, 60), "roll: fore-aft axis"),
          (PITCH_COL, "pitch/knee/ankle: lateral axis")]


def with_legend(img):
    out = Image.new("RGBA", (W, H + 50), (255, 255, 255, 255))
    out.paste(img, (0, 0))
    draw = ImageDraw.Draw(out)
    f = font(17)
    x = 12
    for col, text in LEGEND:
        draw.ellipse([x, H + 16, x + 18, H + 34], fill=col + (255,))
        draw.text((x + 24, H + 13), text, font=f, fill=(0, 0, 0, 255))
        x += 36 + draw.textlength(text, font=f)
    return out.convert("RGB")


VIEWS = [
    # suffix, key, azimuth, elevation, distance, title, limbs, look-at body, label side, joint types
    ("1_left_leg", "STAND", 90, -5, 0.38, "1. Left leg: 5 joints (right = mirror)",
     ("left",), "left_thigh", "right", None),
    ("2_legs_front", "STAND", 180, -10, 0.42, "2. Both legs, front view",
     ("left", "right"), "left_hip_roll_link", "right", None),
    ("3_tail", "STAND", 315, -15, 0.40, "3. Tail: 4 joints, no ankle",
     ("rear",), "rear_thigh", "left", None),
    ("4_spider_yaw", "SPIDER", 90, -85, 0.42, "4. Spider, top: hip yaw turns legs out",
     ("left", "right", "rear"), None, "right", ("hip_yaw",)),
    ("5_spider_leg", "SPIDER", 180, -20, 0.42, "5. Spider, front: left leg chain",
     ("left",), "left_thigh", "right", None),
]


def main(out_dir=ROOT / "media"):
    m = mujoco.MjModel.from_xml_path(str(ROOT / "models/tripod/scene.xml"))
    d = mujoco.MjData(m)
    for suffix, key, az, el, dist, title, limbs, body, side, types in VIEWS:
        img = panel(m, d, key, az, el, dist, title, limbs, body, side, types)
        path = Path(out_dir) / f"tripod_joints_{suffix}.png"
        with_legend(img).save(path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
