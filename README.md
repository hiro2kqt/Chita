# octo

Small legged-robot experiments in MuJoCo. Main design: a tripod robot with two
5-DoF legs and a rear leg that doubles as a tail, sized for Feetech HD-1910
servos, a 2S LiPo and 3D-printed PETG parts.

## Layout

| path | what |
|---|---|
| `robots/tripod/` | the tripod model: `spec.py` (all inputs) -> `build.py` -> `validate.py` / `strength.py` -> renders; see its README |
| `robots/tripod/releases/<version>/` | frozen model + short report per version |
| `scripts/` | earlier drafts and helpers (Microduck legs-only model, shape drafts, gallery) |
| `media/` | renders |

Not in git: `external/` (Pollen Robotics microduck repos), `mujoco_menagerie/`,
generated `models/` (rebuild with the scripts).

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install mujoco numpy pillow
.venv/bin/python robots/tripod/build.py
.venv/bin/python robots/tripod/validate.py
.venv/bin/python -m mujoco.viewer --mjcf=models/tripod/scene.xml
# or open a frozen release directly:
.venv/bin/python -m mujoco.viewer --mjcf=robots/tripod/releases/0.1.0/scene.xml
```

New release: bump `VERSION` in `robots/tripod/spec.py`, then
`.venv/bin/python robots/tripod/release.py`.

## Licences

Code in this repo: the author's. `scripts/make_legs.py` and `scripts/make_tripod.py`
build on the Microduck model by Pollen Robotics (CC-BY-NC-SA-4.0); their outputs and
the Microduck renders in `media/` (`biped_gallery.png`, `microduck_legs.png`) carry
that licence. The tripod model in `robots/tripod/` uses only primitive shapes and
does not include Pollen meshes.

## Changelog

### 0.1.0 (2026-12-10)

First detailed tripod model.

- Body 110 x 80 x 36 mm with 2S 1000 mAh LiPo, ESP32-S3, bus adapter, IMU, 5 V buck.
- Two main legs, 5 DoF each (Microduck order: hip yaw, roll, pitch, knee, ankle),
  under the body with a vertical hip yaw so a ~64 deg yaw turns them into spider legs.
- Rear leg / tail: 4 DoF (no ankle), point tip.
- 14 x HD-1910 servos, total 765 g.
- Poses: STAND (biped, tail up, auto-balanced) and SPIDER (3 legs).
- Checks: 11 pass, 1 warn (spider: lifting one leg tips the body; needs a dynamic gait).
- Tried and dropped: hips at the front corners for an upright humanoid stance
  (loses the spider stance).
