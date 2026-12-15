# Static crawl test

seed 0; terrain tiles up to 15 mm, then a 30 mm step at x = 0.70 m; step 35 mm, lift 25 mm, CoM margin target 15 mm

- result: **FELL** after 2 leg steps, 9.6 s sim time
- distance (CoM): -15.5 cm, speed -1.6 cm/s
- worst body tilt: 180.0 deg
- peak servo torque: left_knee 0.98 Nm (100% stall)

| t s | leg | CoM margin planned / actual mm | foot clearance mm | IK err mm | foot placed err mm | tilt deg | note |
|---|---|---|---|---|---|---|---|
| 0.5 | rear | +15 / +11 | 12 | 20.2 | 8 | 7.3 |  |
| 5.0 | left | -14 / -90 | 126 | 295.2 | 325 | 180.0 | shift cut to 4% (reach) |
