# Lift strength report

motor HD-1910-C001: stall 0.98 Nm, no-load 11.9 rad/s; servo loop kp 12.0, kd 0.25; robot 765 g (7.5 N)

(squat_up starts from the deepest in-range crouch: knee 1.85 rad)
## squat_up: body 137 -> 174 mm in 0.8 s
nominal mass: reached (end height 174 mm, upright min 1.00)

| joint | peak torque Nm | % stall | time at limit |
|---|---|---|---|
| left_knee | 0.27 | 28 | 0% |
| right_knee | 0.27 | 28 | 0% |
| left_ankle_pitch | 0.13 | 13 | 0% |
| right_ankle_pitch | 0.13 | 13 | 0% |
| left_hip_pitch | 0.09 | 9 | 0% |
| right_hip_pitch | 0.09 | 9 | 0% |

max extra payload on the body: **2380 g** (= 311% of robot mass)

## spider_up: body 55 -> 109 mm in 0.8 s
nominal mass: reached (end height 108 mm, upright min 1.00)

| joint | peak torque Nm | % stall | time at limit |
|---|---|---|---|
| rear_knee | 0.31 | 31 | 0% |
| left_knee | 0.27 | 27 | 0% |
| right_hip_pitch | 0.27 | 27 | 0% |
| right_knee | 0.27 | 27 | 0% |
| left_hip_pitch | 0.26 | 26 | 0% |
| rear_hip_pitch | 0.24 | 25 | 0% |

max extra payload on the body: **3711 g** (= 485% of robot mass)

## Summary
- squat_up: OK, worst left_knee 0.27 Nm (28% stall), payload margin 2380 g
- spider_up: OK, worst rear_knee 0.31 Nm (31% stall), payload margin 3711 g
