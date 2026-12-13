# Training runs

Every training run gets the next number: `rNN` (global, in start order, whatever
the task). Use it everywhere:

- run name: `--agent.run-name rNN` (log folder `logs/rsl_rl/tripod_crawl/<date>_rNN`),
  console log `train_rNN.log`;
- a fine-tune names its parent run and checkpoint in the table, and loads it from
  `logs/rsl_rl/tripod_crawl/rNN_base/`;
- a kept checkpoint: `policies/rNN_itIIII.pt`; shared-drive folders `runs/rNN`,
  `videos/rNN`, `eval/rNN_*`.

Runs before r14 kept their old names (in brackets); their files are not renamed.

| run | old name | task | start | iterations | result |
|---|---|---|---|---|---|
| r01 | v1 | crawl | scratch | 240 | stands still |
| r02 | v2 | crawl | scratch | 350 | steps in place, spins |
| r03 | v3 | crawl | scratch | 500 | moves ~70%, leg vibration |
| r04 | v4 | crawl | scratch | 2000 | crawls fwd/back; `policies/crawl_v4_model_1999.pt` |
| r05 | v5 | crawl | r04 @1999 | +400 | arcs; weak in-place turn; `policies/crawl_v5_model_2398.pt` |
| r06 | v6 | crawl | r05 @2398 | +800 | smoother; turn in place L 78% R 20%; `policies/crawl_v6_model_3197.pt` |
| r07 | v6 scratch | crawl | scratch | 950 (stopped) | plateau, falls |
| r08 | v6 from v4 | crawl | r04 @1999 | +800 | symmetric, weak in-place turn |
| r09 | lean_v1 | lean | scratch | ~600 (stopped) | lopsided stance, std 0.13 |
| r10 | lean_v2 e02 | lean | scratch | 4000 | lean 1-2 deg error, 0 falls; left foot skates; `policies/lean_v2_model_3999.pt` |
| r11 | lean_v2 e03 | lean | scratch | ~2600 (stopped) | entropy 0.03, never learned |
| r12 | lean_v3 | lean (finetune) | r10 @3999 | +450 (stopped) | twist halved, turns better; left foot still skates |
| r13 | lean_v3b | lean (finetune) | r12 @4400 | +1200 | stance_too_long x4: left foot still skates |
| r14 | - | lean | scratch | ~650 (stopped) | steps >= 1 cm, every foot per cycle, level pose, flat feet: even stance, but every foot tapped ~7 times/s, 6 mm strides |
| r15 | - | lean | scratch | ~60 (stopped) | r14 + one step per foot per cycle; restarted as r17 with the action filter |
| r16 | - | biped | scratch | ~60 (stopped) | two main legs, rear leg as a tail; restarted as r18 with the action filter |
| r17 | - | lean | scratch | ~550 (stopped) | r15 + action filter (alpha 0.3): stood still on all feet, no steps |
| r19 | - | lean | scratch | ~1300 (stopped) | r17 with scuff / extra-step costs 0.5, filter alpha 0.5: walks ~0.11 m/s pushing with the rear leg, main feet slide; single-foot flicks under 0.2 s |
| r20 | - | lean slow | scratch | ~650 (stopped) | Mjlab-Lean-Slow-Flat-Tripod: 0.8 Hz clock, commands ~half, joint speed cost, CoM over the stance feet: stood still (tracking std 0.075 paid 53% for standing at 0.06 m/s) |
| r21 | - | lean slow | scratch | ~400 (stopped) | r20 + tracking std 0.03 m/s and 0.15 rad/s, progress weight 3: moved, but by 300 held the rear foot up for good to collect com_over_support |
| r22 | - | lean slow | scratch | ~1250 (stopped) | r21 + com_over_support only during a step: walks 83-87%, no falls, slow joints; main feet only pop up for 20-30 ms (bouncing) |
| r23 | - | lean slow | scratch | ~600 (stopped) | r22 + micro_hop, trunk vertical speed cost x2: hovered the rear foot again (tapping it down to reset the air-time cap) |
| r24 | - | lean slow | scratch | ~700 (stopped) | r23 with balanced_step: walks, but the main feet still slide and pop up for ~30 ms; balanced steps never happened. Walking approach dropped for now |
| r25 | - | reach | scratch | ~450 (stopped) | Mjlab-Reach-Flat-Tripod: shift hips over two feet, lift the third, reach left / right / out. Shifted ~15 mm toward the line, never lifted; std 0.19 |
| r26 | - | reach | scratch | ~550 (stopped) | r25 + no early-landing cost, micro_hop -0.5, hold floor, entropy 0.025: lifted the right foot 7-8 cm short of the line (tipping); shift ~-20 mm in training |
| r27 | - | reach | scratch | ~900 (stopped) | reward review: no pose pull, lift from 1 cm, hold only within 2 cm of the line, linear far shift term, hip-relative directions: shifted 58 -> 29 mm short, same for every command, then flat; never lifted |
| r28 | - | reach (finetune) | r27 @1000 | +350 (stopped) | shift x3, hold threshold 7 -> 2 cm: shift -29 -> -3 mm, but by standing the CoM on the rear foot (on both main-foot lines at once), rear leg as a post |
| r29 | - | reach (finetune) | r27 @1000 | +400 (stopped) | r28 + CoM over the middle half of the stance feet: drew the main feet together so both main-foot lines coincided; no lifts |
| r30 | - | reach (finetune) | r27 @1000 | +2000 | r29 + shift/hold scale with the lifted foot's distance from the stance line (full at 12 cm; hold needs >= 6 cm) |
| r31 | - | reach | scratch | ~1400 (stopped) | same rewards as r30, from scratch: same as r30, shift -12 mm, no lifts. Static analysis: lifting a main foot leaves a sliver of support (plate + rear sphere tip, CoM margin <= 7 mm), less than servo sag |
| r18 | - | biped | scratch | 4000 (on hold) | r16 + action filter, step costs as r19, 0.8 Hz clock, joint speed cost, tracking as r21 |
| r32 | - | reach, t_foot model | scratch | ~2800 (stopped) | r30 rewards on the t_foot model: shift -24 -> -10 mm by 1000, then flat; one posture for every command, no lifts in eval |
| r33 | - | imitate reach, t_foot model | scratch | 4000 | follow the 3 cm key-pose references; 6 pairs. Joint error 0.02-0.035 rad, 0 falls; rear foot up when it should be 93-94%; left ccw 19%, right cw 20%, the other main-foot directions 1-3%. Plateau from ~1500. `policies/r33_it3999.pt` |
| r34 | - | imitate reach, t_foot_ankle_light_noyaw | scratch | 4000 | key poses with the lifted foot clear of the floor, tail with a 12 g ankle servo (5 tail servos). Rear foot up on cue 93-94% both ways; left out (ccw) 86%; right out 11%; inward 0%; 0 falls. `policies/r34_it3999.pt` |
| r35 | - | imitate walk, t_foot_ankle_light_noyaw | scratch | 3000 (Vast RTX 3060) | Mjlab-Imitate-Walk-Flat-Tripod: follow the tri_walk crawl (ref30: 30 s, 6 deg / 10 deg tilt limits, rubber soles); joints, trunk, trunk xy and heading vs the reference, contacts. Reference tail lifts are mostly 0-1 mm (the scripted tail drags). `scripts/eval_walk.py` every 500. Result at 2999: 0 falls, joint error 0.031 rad, feet up on cue 32/29/81 % (left/right/rear), travel 2.1 cm of 12.4 |
| r36 | - | imitate walk v2 | scratch | 3000 | r35 stood still by 1000 (0 cm, no lifts, std 0.15). Position std 3 -> 8 cm, weight 3; walk_lift 4 (ref foot up and really >= 1 cm off the ground); entropy 0.02, init std 0.4. By 2000: feet up on cue 97-99 % all three, joint error 0.035, mean travel -5.6..+1 cm with 9 cm drift; one video robot tracked the reference travel. Final (start-frame metric, evals 2500/2999): travel 14.2 / 11.8 cm of 12.4, drift 1.7 / 1.3 cm, every one of 16 robots 10.6-13.1 cm whatever its start yaw, feet up 97-100 %, 0 falls. The policy walks in its own frame despite the random spawn |
| r37 | - | imitate walk v3 | scratch | 3000 | r35/r36 inherited the crawl reset (xy +-20 cm, yaw +-pi) while the position and heading terms compare with a fixed path from the env origin along +x, and eval_walk measured world x. V3 = V2 + spawn on the reference start pose (xy 0, yaw +-0.05); eval now measures travel in each robot's start frame. Result at 2999: 8.0 cm of 12.4, drift 5.9 cm, feet up 97/95/99 %, 0 falls. Early on it dragged the main feet (0 % lifts at 1000) while already travelling 11.6 cm; lifts came by 2000. Worse than r36 |
| r38 | - | imitate walk v4, ref stride 80 x1 | scratch | 2000 (RTX 5090) | V4: tri_walk reference (stride 80, knee pull 0.3, lift margin 12 mm, speed x1) looping one steady 3-step cycle, 40 s episodes; trunk targets in the spawn frame (random yaw); walk_lift tail x2; knee_inward -0.5; foot friction 0.8-1.6; actor without base linear velocity and twist command. Result at 2000: 0/16 falls, 26.1 cm of 26.0 in 38 s, drift 2.9 cm, joint error 0.088, lifts L100 R97 tail97 %. At 900 already 27.2 cm, tail 99 % |
| r38b | - | imitate walk v4, ref stride 80 x1 | scratch | 1000 (8192 envs, RTX 5090) | r38 with twice the envs, same samples. At 1000: 0/16 falls, 30.1 cm of 26.0, drift 2.3 cm, joint error 0.130, lifts L98 R99 tail97 % |
| r39 | - | imitate walk v4, ref stride 80 x1.5 | scratch | 1000 (8192 envs, RTX 5090) | as r38b on the x1.5 reference. At 1000: 0/16 falls, 39.4 cm of 37.3, joint error 0.046, lifts L97 R100 tail100 %, but every robot drifts right 1-22 cm (mean 11.5) |
| r40 | - | imitate walk v5, ref stride 80 x1.5 | scratch | 1000 (8192 envs, RTX 5090) | r39 with the looped cycle straightened. At 1000: 0/16 falls, 34.7 cm of 37.3, drift 6.5 cm (r39 11.5, still to the right), joint error 0.047, lifts L95 R99 tail100 % |
| r41 | - | imitate walk v5 rough, ref x1.5 | r39 model_1000 | +500 (8192 envs) | uneven ground (a third flat, bumps up to 8 mm, waves up to 1 cm). On it: r39 3/16 falls, 32.9 cm, lifts 64/77/62 %; r41 at 1300 2/16, 47.0 cm, 92/98/98 %; at 1499 2/16, 44.8 cm, drift 19.6 cm |
| r38s | - | imitate walk v4 + tail twist, ref x1 | scratch | 2000 (4096 envs) | r38 + tail_twist -0.05 (rear hip yaw, hip roll, T-bar roll speed squared; x1 tail down, x0.25 swinging). At 2000: 0/16, 27.2 cm of 26.0, drift 1.3 cm, lifts 100/97/98 %, tail twist 0.52/0.56 rad/s (r38: 0.58/0.77, drift 3.3) |
| r39s | - | imitate walk v4 + tail twist, ref x1.5 | scratch | 1000 (8192 envs) | r39 + tail_twist. At 1000: 0/16, 41.7 cm of 37.3, drift 11.0 cm, lifts 97/100/100 %, tail twist 0.51/0.59 rad/s (r39: 0.59/0.52, drift 9.8) |
| r42 | - | imitate walk v6, ref x1.5 | scratch | 1000 (8192 envs) | V5 + loop heading change removed + sideways position width 3 cm. At 1000: 0/16, 44.0 cm of 37.3, drift 9.0 cm, lifts 100/100/100 %; trunk turns -30 deg over 38 s |
| r43 | - | imitate walk v7, ref x1.5 | scratch | 1000 (8192 envs) | V6 + heading weight 3, std 0.05 rad. At 1000: drift 10.0 cm, trunk turns -30 deg: the narrow exp() term goes flat once the error is large. Every walk so far turns 20-40 deg right in 38 s (r39 -21, r40 -36, r42 -30): that is the drift |
| r44 | - | imitate spin ccw | scratch | 1000 (8192 envs) | Mjlab-Imitate-Spin-Flat-Tripod, tri_walk spin 30 deg/cycle ccw reference, rotating loop. At 1000: 0/16 falls, trunk turned +134 deg in 40 s (reference +129), lifts 98/96/100 % |
| r45 | - | imitate spin cw | scratch | 1000 (8192 envs) | as r44, clockwise. At 1000: 0/16 falls, only -64 deg of -129 (500: -89, 800: -30), lifts 95/98/100 % |
| r46 | - | imitate walk v8, ref x1.5 | scratch | 1000 (8192 envs) | V6 + heading_sq -2.0. At 1000: 36.3 cm, drift 6.8 cm, trunk still turns -37 deg, lifts 100/100/100 % |
| r45b | - | imitate spin cw | r45 model_1000 | +500 (8192 envs) | trained longer: -61 deg of -129 at 1499, 0/16 falls. The narrow heading term stays flat; see r48 |
| r47 | - | imitate walk v9, ref x1.5 | scratch | 1000 (8192 envs) | V8 + joint tracking loosened (weight 1, std 0.3). At 1000: 0/16, 41.6 cm of 37.3, drift 2.9 cm, trunk turned -5 deg on average (-31..+13; r39 -21, r46 -37), lifts 93/100/100 %, joint error 0.105 |
| r48 | - | imitate spin cw (mirrored ref) | scratch | 1000 (8192 envs) | Spin-V2 on spin_cwm.json (the ccw reference mirrored). At 1000: 0/16 falls, trunk turned -134 deg in 40 s (reference -129), lifts 97/98/100 %: the clockwise spin now matches r44 |
| r49 | - | imitate walk v8, symmetrised ref x1.5 | scratch | 1000 (8192 envs) | From scratch on walk_s80_x15sym.json. Over 40 s at 1000: 35.8 cm of 37.6, drift 9.9 cm, trunk -47 deg: worse than r50 (fine-tuned from r39). Its 200-800 evals ran only 29 s (eval bug, fixed) |
| r50 | - | imitate walk v8, symmetrised ref x1.5 | r39 model_1000 | +500 (8192 envs) | r39 fine-tuned on walk_s80_x15sym.json. Over 40 s at 1499: 0/16, 44.7 cm of 37.6, drift 3.5 cm, trunk -12 deg (-25..+3; r39 -21), joint error 0.062, lifts 98/100/99 %. Kept: checkpoints/r50 |
| r51 | - | imitate walk v8, sym ref x1.5 sped up x1.3 | r39 model_1000 | +500 (8192 envs) | At 1499 (40 s): 46.2 cm of 50.5 (~12 mm/s), drift 8.7 cm, trunk -40 deg, lifts 100/100/100 % |
| r52 | - | imitate walk v8, sym ref x1.5 sped up x1.6 | r50 model_1499 | +500 (8192 envs) | At 1900: 68.0 cm of 70.8 in 40 s (~17 mm/s), drift 5.0 cm, trunk -9 deg, lifts 99/100/100 %, 0 falls (kept: checkpoints/r52/model_1900.pt). At 1998: drift 14.2, trunk -28: the heading still wanders |
| r53 | - | imitate walk v9, sym ref sped up x1.6 | r52 model_1900 | +500 (8192 envs) | loose joints + squared heading cost on r52: heading swings -38, -12, +69, +29, -28 deg over 2000-2399; no better than r52 at 1900 |
| r54 | - | imitate walk v10, sym ref x1.5 | scratch | 1000 (8192 envs) | heading error observed. At 1000: 0/16, 44.8 cm of 37.6, trunk +1 deg (reference +1; every robot +1..+2), but every robot drifts +10..+13 cm left (straight heading, crabbing ~14 deg) |
| r55 | - | imitate walk v10, sym ref sped up x1.6 | scratch | 1000 (8192 envs) | heading error observed. At 1000: 0/16, 78.7 cm of 70.8 in 40 s (~20 mm/s), trunk +2 deg (reference +2), drift +11 cm left on every robot, right foot lifts only 58 %. Kept: checkpoints/r55 |
| r56 | - | imitate walk v11, sym ref sped up x1.6 | r55 model_1000 | +500 (8192 envs, Vast RTX 2060S) | lateral_sq -50. Best at 1200: 0/16, 77.3 cm of 70.8 in 40 s (~19 mm/s), drift 6.2 cm, trunk +2 deg (reference +2), lifts 98/100/100 % (r55's right foot 58 % fixed). Remaining sideways ~6-10 cm is mostly the reference's own start offset (+2.7 cm) plus its +2 deg heading. Kept: checkpoints/r56 |
| r57 | - | biped (2 legs, tail up), t_foot_ankle_light_noyaw | scratch | 1500 (8192 envs, RunPod A4500) | eval_policy model_1499: 0 falls in every scenario; forward cmd 0.12 -> 0.160 m/s, cmd 0.20 -> 0.210 m/s; backward 0.08 -> 0.152; sideways 0.05 -> 0.265 (overshoots, heading drifts 20 deg); turns 0.68-0.73 rad/s for 0.5. Gait quality (stepping vs hopping) not yet checked |
| r58 | - | imitate omni (8 directions), V11 terms | scratch | 1000 (8192 envs, RunPod A4500) | MultiWalkCommand (tasks/walk_multi.py), one tri_walk --dir reference per 45 deg (135/270/315 mirrored). model_1000, random directions: 0/16, 22-40 cm in 40 s (6-10 mm/s), trunk +2 deg, lifts 87/86/99 %. Direction 0: 23.6 cm of 26.1, drift 2.8 cm. Slow because the direction references are x1 (r56's is x1.5 x1.6) |
| r59 | - | imitate walk v11 rough, sym ref x1.6 | r56 model_1200 | +500 (8192 envs, RunPod A4500; the Vast run was lost when the machine expired) | Rough ground. Best at 1500: 0/16, 66.6 cm of 70.8 (~17 mm/s), drift 4.5 cm, trunk +1 deg, lifts 95/93/93 %. 1300/1400/1600: 3/2/3 falls; 1699: 0/16, 59.0 cm, drift 10.4 cm. Kept: checkpoints/r59 |
| r60 | - | imitate omni, direction refs (x1) time-scaled x1.6 | r58 model_1000 | +600 (8192 envs, RunPod A4500) | walk_omnif16_*.json. Random directions: 0/16 all checkpoints; model_1599: 21-73 cm per robot (mean 51.5, ~13 mm/s), trunk +1 deg, lifts 90/98/100 %. Kept: checkpoints/r60 |
| r61 | - | imitate omni, direction refs (x1) time-scaled x2.4 | r60 model_1599 | +600 (8192 envs, RunPod A4500) | tri_walk --speed 1.5 fell in 5 of 8 directions, so x1 refs compressed x2.4. Best model_1900 (1800 similar; later ones slower): random dirs 0/16, mean 81 cm (~20 mm/s). Per direction (eval_dirs.sh, along / sideways / lifts L-R-T): 0: 15.7 mm/s, -6.2 cm, -5.6 deg; 45: 9.3 mm/s, -10.8 cm, -16 deg, right foot lifts 16 %; 90: 26.0 mm/s, -2.2 cm; 135: 19.8 mm/s, +10.1 cm; 180: 24.9 mm/s, -6.0 cm; 225: 18.6 mm/s, -1.1 cm; 270: 29.0 mm/s, -5.9 cm; 315: 4.8 mm/s, left foot lifts 16 %. 0/16 falls everywhere. Weak: the 45 reference (315 is its mirror) and a rightward bias at 0. Kept: checkpoints/r61 |

| r62 | - | imitate omni x2.4, loop start fixed for 0/45/315 | r61 model_1900 | +600 (8192 envs, RunPod A4500) | scripts/ref_cycles.py showed r61 looped bad cycles: 45 (and its mirror 315) looped steps 9-11 where the right foot lifts 2 mm, 0 looped a cycle heading -12.8 deg. JSON loop_from_step: 0 -> step 12 (+0.3 deg), 45/315 -> step 14 (lifts 16/12 mm, +1.7 deg). Result model_2499 per direction (mm/s, angle off course): 0: 24.7, -2.5; 45: 17.3, +8.5 (right foot lifts 90 %, r61 16 %); 90: 23.5, +4.3; 135: 17.5, +4.2; 180: 22.1, +0.7; 225: 16.6, -6.7; 270: 28.7, +3.7; 315: 19.2, 0.0. Mean 21.2 mm/s (r61 18.5), slowest 16.6 (r61 4.8), mean |angle| 3.8 deg; 0/16 falls and >= 90 % lifts in every direction. Kept: checkpoints/r62 (2499, 2200) |
| r63 | - | biped fast: forward commands up to 0.35 m/s | r57 model_1499 | +800 (8192 envs, RunPod A4500, running) | Mjlab-Biped-Fast-Flat-Tripod (r57's curriculum never reached its 0.20 stage: it switches at 1500 it). eval_policy adds forward 0.30 / 0.35 |
