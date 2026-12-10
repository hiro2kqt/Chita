# Tripod model validation report

motor HD-1910-C001, material PETG, model models/tripod/scene.xml

## Mass budget
| category | g | % |
|---|---|---|
| servo | 420 | 55 |
| struct | 123 | 16 |
| battery | 70 | 9 |
| wiring | 57 | 7 |
| fasteners | 56 | 7 |
| electronics | 39 | 5 |
| **total** | **765** | |

## Hold test and static joint torque (3 s, position servos only)
| pose | upright min | height drift mm | max slip mm | worst joint | torque Nm | % stall |
|---|---|---|---|---|---|---|
| STAND | 0.998 | -1.5 | 0.0 | left_knee | 0.095 | 10 |
| SPIDER | 1.000 | -2.5 | 1.7 | rear_hip_pitch | 0.095 | 10 |

## Single-leg support while running (STAND-based, foot under the CoM)
mid-stance 2.5x weight toward the CoM; braking 1.5x weight + 30% backward

| joint | mid-stance Nm | braking Nm | % stall (worst) |
|---|---|---|---|
| left_hip_yaw | 0.11 | 0.06 | 11 |
| left_hip_roll | 0.64 | 0.38 | 65 |
| left_hip_pitch | 0.41 | 0.62 | 63 |
| left_knee | 0.45 | 0.47 | 48 |
| left_ankle_pitch | 0.15 | 0.04 | 15 |

## SPIDER: lift one leg (knee folded 0.8 rad, ankle compensates), hold 2 s
| lifted | commanded clearance mm | foot still touching | body tilt deg |
|---|---|---|---|
| left | 29 | True | 10.5 |
| right | 29 | True | 10.4 |
| rear | 40 | True | 12.8 |

## Part interpenetration (visual parts, non-adjacent bodies, > 1 mm)
- STAND: none
- SPIDER: none

## Structure: link side plates (PETG, 2 x 15 x 3 mm)
bending at stall torque: 4.4 MPa vs allowable 12 MPa (printed, layer-dependent; impacts not covered)

## Power (2S LiPo)
- STAND holding: 1.33 A -> 36 min (80% of 1.0 Ah)
- SPIDER holding: 1.41 A -> 34 min (80% of 1.0 Ah)
- worst case all servos stalled: 28 A (battery must supply this briefly: >= 28C; wiring/fuse sized for it)

## Speed
no-load 11.9 rad/s; hip swing alone moves the foot at most 1.25 m/s (torque is ~0 at that speed: real gait well below)

## Summary
- **PASS** mass: total 765 g (limit 1000 g), servos 55%
- **PASS** hold: STAND: holds (upright min 0.998)
- **PASS** torque: STAND: worst left_knee 0.095 Nm (10% stall, continuous 0.35 Nm)
- **PASS** hold: SPIDER: holds (upright min 1.000)
- **PASS** torque: SPIDER: worst rear_hip_pitch 0.095 Nm (10% stall, continuous 0.35 Nm)
- **PASS** support: running: worst left_hip_roll (mid-stance) 0.64 Nm (65% stall)
- **WARN** gait: tripod: body tips when lifting left (10 deg), right (10 deg), rear (13 deg): 2 contacts = support line, so a crawl needs a dynamic gait, a body shift over the stance line, or the body/tail as a 4th contact
- **PASS** overlap: STAND: no interpenetration
- **PASS** overlap: SPIDER: no interpenetration
- **PASS** ranges: all keyframe targets in range
- **PASS** structure: plate stress 4.4 MPa / 12 MPa allowable
- **PASS** power: peak 28 A needs 28C; battery rated 35C x 1.0 Ah
- **INFO** speed: foot speed bound from hip swing 1.25 m/s
