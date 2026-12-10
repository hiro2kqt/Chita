# Tripod robot model: edit -> build -> validate loop

Detailed MuJoCo model of the tripod-leg/tail robot
(docs/ideas/01_tripod_leg_tail.md) sized for Feetech HD-1910-C001 servos,
3D-printed brackets, a 2S LiPo and an ESP32-class controller.

## Files

| file | role |
|---|---|
| `spec.py` | **the only file to edit by hand**: motor, materials, electronics, geometry, poses, thresholds. Every number is tagged `[spec]`, `[est]`, `[meas]` or `[TODO]` |
| `build.py` | spec -> `models/tripod/{robot,scene}.xml`, `mass_ledger.json`, `actuators.json`; auto-balances poses marked `balance` |
| `validate.py` | physical checks -> `reports/latest.md`; exit 1 on FAIL |
| `strength.py` | dynamic lift tests with the motor torque-speed limit + max payload -> `reports/strength.md` |
| `render.py` | keyframes -> `media/tripod_poses.png` |
| `render_joints.py` | joint markers -> `media/tripod_joints_*.png` |

## Loop

```bash
cd ~/working/mujoco
.venv/bin/python robots/tripod/build.py          # 1. generate
.venv/bin/python robots/tripod/validate.py       # 2. check (PASS/WARN/FAIL)
.venv/bin/python robots/tripod/strength.py       # 2b. can the servos lift it?
MUJOCO_GL=egl .venv/bin/python robots/tripod/render.py   # 3. look
python -m mujoco.viewer --mjcf=models/tripod/scene.xml   # 4. poke at it
# 5. change spec.py, repeat. Commit spec.py + report together.
```

Rules:
- Never edit generated XML; change `spec.py` or `build.py`.
- A FAIL blocks training. A WARN is a known limit to design around or accept.
- When a `[TODO]` value is measured on hardware, change it to `[meas]` and rerun.

## Stages after the model passes

1. **Bench-measure one servo** (Microduck's `xl330_test_bench` is the template):
   stall torque at 7.4 V, torque-speed curve, friction, backlash, firmware
   P gain, bus latency. Replace the `[TODO]` values.
2. **mjlab robot config**: load `models/tripod/robot.xml`, `DcMotorActuatorCfg`
   from `actuators.json`, delay/latency and friction randomisation.
3. **First task** (biped stand/walk with the rear leg held as a tail), train on GPU.
4. **CAD** (Onshape) once proportions are frozen; export with onshape-to-robot
   and re-run `validate.py` on the exported model.
5. **Print one leg**, compare measured mass/CoM/torques with the model.

## What the model includes / omits

Includes: real servo size and mass on each joint axis, printed bracket and
plate masses from volume x density x fill, battery and electronics placed in the
body, wiring and fastener mass, joint ranges, armature/damping/friction,
torque limit, foot friction, IMU site and sensors named as in Microduck.

Omits (known gaps): torque-speed curve in plain MuJoCo (mjlab's DcMotor adds
it), gear backlash, battery voltage sag, thermal limits, compliance of printed
parts, cable drag, exact CAD geometry and collision shapes.
