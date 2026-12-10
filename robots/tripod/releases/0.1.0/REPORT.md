# Tripod robot model 0.1.0

Date: 2026-12-10. Status: **model checks pass; no training task yet**.

Two main legs (5 servos each) and a rear leg that doubles as a tail (4 servos, point tip). Biped stance with the tail up, or a 3-leg spider stance (side hips turned out ~64 deg).

![poses](img/tripod_poses.png)

## Key numbers

| | |
|---|---|
| Mass | 765 g (servos 420 g) |
| Servos | 14 x HD-1910-C001, stall 0.98 Nm (6 V figure), 11.9 rad/s |
| Power | 2S LiPo 1000 mAh 35C |
| Frame | printed PETG |
| Leg | thigh 52.5 mm, shank 52.5 mm |

## Is it physically plausible?

| Check | Result |
|---|---|
| Hold STAND pose, servos only | holds; worst joint left_knee 0.095 Nm (10% of stall) |
| Hold SPIDER pose, servos only | holds; worst joint rear_hip_pitch 0.095 Nm (10% of stall) |
| Lift: squat_up (137 -> 174 mm) | OK; worst left_knee 28%; still lifts +2380 g |
| Lift: spider_up (55 -> 109 mm) | OK; worst rear_knee 31%; still lifts +3711 g |
| Running, one foot | worst left_hip_roll (mid-stance) 0.64 Nm (65% stall) |

Checks: 11 pass, 1 warn, 0 fail.

## Open issues

- **WARN** Lifting one leg in the spider stance leaves 2 contacts (a line), so the body tips ~10-13 deg. The spider crawl must be dynamic, shift the body first, or use the body/tail as a 4th contact. Design property, not a tuning issue.

## Not modelled yet / to measure

- Servo values tagged [TODO] in spec.py: 7.4 V stall torque, friction, backlash, firmware gain, bus latency (bench test one servo).
- Battery sag, heat, printed-part flex, cable drag.

## Files

`scene.xml` / `robot.xml` (open with `python -m mujoco.viewer --mjcf=scene.xml`), `spec.py` (all inputs), `actuators.json` (motor parameters for mjlab), `details_*.md` (full check output), `img/`.
