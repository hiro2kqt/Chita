window.TIMELINE = [
{
"title": "Biped r95 [2 legs]: cadence that follows the command",
"when": "2026-12-15 18:07",
"kind": "RL",
"versions": [
{
"v": "X",
"name": "r95",
"what": "[2 legs] r67 fine-tuned 800 it (Biped-Cadence2): gait clock 0.6 Hz at rest rising to 1.4 Hz at 0.6 m/s (phase integrated per step), forward commands to 0.65, knee torque above 0.35 N m costs.",
"res": "model_4695: 0 falls; top 0.50 m/s (r67 0.52); slow commands still overshoot, slightly more than r67 (0.12 -> 0.24 m/s): it lengthened its steps instead. Knee RMS 0.41-0.43 N m (r67 0.45).",
"clips": [
{
"f": "r95_r95_1_forward_0_35.mp4",
"cap": "r95 1 forward 0.35"
},
{
"f": "r95_r95_2_forward_0_60.mp4",
"cap": "r95 2 forward 0.60"
},
{
"f": "r95_r95_3_forward_0_80.mp4",
"cap": "r95 3 forward 0.80"
}
]
}
]
},
{
"title": "Stand-up r97 [3 -> 2 legs]: upright trunk and symmetric legs on uneven ground",
"when": "2026-12-15 17:34",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r97",
"what": "[3 -> 2 legs] r94 fine-tuned 1500 it on the uneven ground of r92 (Standup-V7-Rough, two-way tail knee model): trunk tilt beyond 5 deg costs, trunk height held (std 2 cm), left-right leg symmetry (hip pitch, knee, ankle).",
"res": "model_4898. Flat ground: trunk roll -6.1 / pitch -9.3 deg (r94 -19.7 / -26.9), height 17.3 cm (r94 14.7), both knees straight. Tail servos 1..5 = -2, 0, -40, -31, -9 deg (target 0, 0, -19, -34, 0), off the ground. CoM +0.52 cm; backward push 0.3 m/s 0 % fell, 0.4: 25 %; forward 0.3: 56 %. Uneven ground: stood 97 % at row 3, 77 % at row 6, 56 % at the hardest row (r92 98 %). Known issue: the two legs touch each other 99 % of the time (shanks and feet pressed together).",
"clips": [
{
"f": "r97_r97_bumps.mp4",
"cap": "r97 bumps"
},
{
"f": "r97_r97_slope.mp4",
"cap": "r97 slope"
},
{
"f": "r97_r97_stand_side135.mp4",
"cap": "r97 stand side135"
},
{
"f": "r97_r97_stand_side90.mp4",
"cap": "r97 stand side90"
},
{
"f": "r97_r97_steps.mp4",
"cap": "r97 steps"
},
{
"f": "r97_r97_waves.mp4",
"cap": "r97 waves"
}
]
}
]
},
{
"title": "Stand-up r92 / r94 [3 -> 2 legs]: uneven ground; tail pose and CoM",
"when": "2026-12-15 14:54",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r94",
"what": "[3 -> 2 legs] r93 model_2800 fine-tuned 600 it (Standup-V6): an L1 pull of the tail joints to the user's pose (0, 0, -19, -34, 0 deg), wider pose pay.",
"res": "model_3399: tail 4, -8, -54, -50, 1 deg: centred, knee bent the cheetah way; CoM +0.32 cm; backward pushes up to 0.5 m/s 0 % fell (r90 fell at 0.2). But it stands tilted (trunk roll -19.7, pitch -26.9 deg), crouched 14.7 cm, one knee 62 deg and one straight: it met the CoM target by leaning. r97 fixes that.",
"clips": [
{
"f": "r94_r94_stand_side135.mp4",
"cap": "r94 stand side135"
},
{
"f": "r94_r94_stand_side90.mp4",
"cap": "r94 stand side90"
}
]
},
{
"v": "V",
"name": "r92",
"what": "[3 -> 2 legs] r90 fine-tuned 1500 it on uneven ground (tasks/rough_standup.py): bumps, 2 cm steps, 10 deg slopes, 1 cm waves from boxes and convex prisms (height fields gave bad foot contacts on the GPU), terrain curriculum.",
"res": "model_3996: stood at the hardest row 98 % (bumps 100, steps 94, slope 97, waves 100); r90 34 %, r83 32 %. Keeps r90's curled tail and its CoM 1.1 cm behind the feet. Clips with CPU physics fell more often than the GPU score: the contacts differ; clips use GPU physics.",
"clips": [
{
"f": "r92_r92_bumps.mp4",
"cap": "r92 bumps"
},
{
"f": "r92_r92_slope.mp4",
"cap": "r92 slope"
},
{
"f": "r92_r92_steps.mp4",
"cap": "r92 steps"
},
{
"f": "r92_r92_waves.mp4",
"cap": "r92 waves"
}
]
}
]
},
{
"title": "Biped dash r87 [2 legs]: top speed",
"when": "2026-12-15 13:54",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r87",
"what": "[2 legs] r67 model_3896 fine-tuned 800 it, paid for forward speed (dash).",
"res": "model_4695: top 0.655 m/s, 0 falls; 5.4 steps/s, 12.1 cm steps, pitch 16 deg, 8 % flight. Hip pitch at 70 % of the servo speed, torque p99 at stall (0.98 N m), knee RMS 0.48-0.49 N m above the 0.35 continuous rating: too hot for a real servo over long runs.",
"clips": [
{
"f": "r87_r87_1_forward_0_35.mp4",
"cap": "r87 1 forward 0.35"
},
{
"f": "r87_r87_2_forward_0_60.mp4",
"cap": "r87 2 forward 0.60"
},
{
"f": "r87_r87_3_forward_0_80.mp4",
"cap": "r87 3 forward 0.80"
}
]
}
]
},
{
"title": "Fall recovery r89 / r91 [any fall -> 3 legs]: get up from lying still, no jumping",
"when": "2026-12-15 12:19",
"kind": "Scripted",
"versions": [
{
"v": "V",
"name": "r91",
"what": "[any fall -> 3 legs] r89 fine-tuned 800 it: some part of the robot must touch the ground; each airborne step costs, 3 in a row (60 ms) end the episode.",
"res": "model_3097, 256 starts from a settled lying pose: 100 % up and held, median 0.44 s. Whole body airborne (>= 2 steps): 4 % (r89 22 %), on its back 9 % (r89 53 %). Jitter 0. Still gets up fast (~0.4 s).",
"clips": [
{
"f": "r91_r91_recover.mp4",
"cap": "r91 recover"
},
{
"f": "r91_r91_recover_slow4x.mp4",
"cap": "r91 recover slow4x"
}
]
},
{
"v": "V",
"name": "r89",
"what": "[any fall -> 3 legs] r88 fine-tuned 800 it from a bank of 20 000 settled lying poses (gen_lying_bank.py), 8 s episodes; joint speed above 5 rad/s, action rate, jitter once up and hops cost.",
"res": "model_2298: 100 % up and held (r88 92 % / 66 %), jitter 0.00 rad/s (r88 3.3), peak joint speed median 7.7 rad/s (r88 8.7), median 0.42 s. Whole body airborne 22 % (on its back 53 %).",
"clips": [
{
"f": "r89_r89_recover.mp4",
"cap": "r89 recover"
},
{
"f": "r89_r89_recover_slow4x.mp4",
"cap": "r89 recover slow4x"
}
]
}
]
},
{
"title": "Stand-up stance r90 / r93 [3 -> 2 legs]: still tail, tail pose, CoM over the feet",
"when": "2026-12-15 11:47",
"kind": "RL",
"versions": [
{
"v": "X",
"name": "r93 stopped",
"what": "[3 -> 2 legs] r90 fine-tuned on the two-way tail knee model (experiments/t_foot_ankle_light_noyaw_tailknee): the tail posed by the user in the drag tool (tail_pose/index.html; servos 1..5 = 0, 0, -19, -34, 0 deg) may brush the ground (<= 15 % of the weight), tail joints near a limit cost, CoM paid for sitting over the two soles.",
"res": "Stopped at model_2800 (300 it). The CoM part worked: CoM +0.27 cm ahead of the soles (r90 -1.12 cm, behind); backward push 0.3 m/s: 0 % fell (r90 100 %). The tail did not move to the target (servo 3 -116 deg, servo 4 +73 deg): the exp(-err/0.15^2) pose pay is ~0 that far away, so it gives no pull. r94 adds an L1 pull.",
"clips": []
},
{
"v": "V",
"name": "r90",
"what": "[3 -> 2 legs] r83 fine-tuned 500 it: after the ramp tail joint speed costs (tail foot roll x4), pose pull tighter.",
"res": "model_2497: tail foot roll after 3 s 0.1 deg / 0.00 rad/s (r83 11.4 deg / 0.36 rad/s), 0/16 falls. But the tail sits against four joint limits (yaw 95 deg, roll 29, pitch -132, foot roll -46): swung to one side and folded up. CoM 1.12 cm behind the feet; a 0.2 m/s backward push tips it over (forward 0.4 m/s is fine).",
"clips": [
{
"f": "r90_r90_stand_side.mp4",
"cap": "r90 stand side"
}
]
}
]
},
{
"title": "Stand-up r83 [3 -> 2 legs]: tail straight back",
"when": "2026-12-15 09:08",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r83",
"what": "[3 -> 2 legs] r68 fine-tuned 500 it: after the ramp the tail is pulled straight back.",
"res": "model_1998: stands on two legs, 0 falls. The front view hid the tail: side-on it is folded up behind the trunk and its foot keeps flapping (rear_foot_roll 11.4 deg range, 0.36 rad/s RMS after 3 s; r68 19.5 deg, 0.50). r90 stills it.",
"clips": [
{
"f": "r83_r83_stand.mp4",
"cap": "r83 stand"
},
{
"f": "r83_r83_stand_side.mp4",
"cap": "r83 stand side"
}
]
}
]
},
{
"title": "Fall recovery r88 [any fall -> 3 legs]: back up from any fall",
"when": "2026-12-15 08:46",
"kind": "Scripted",
"versions": [
{
"v": "V",
"name": "r88",
"what": "[any fall -> 3 legs] from scratch, 1500 it: dropped from 10-20 cm at a random orientation (on its side, back, nose), joints off by up to 1.5 rad; must return to the SPIDER three-leg stance and hold it. Clip: 8 falls in a row.",
"res": "model_1499, 256 falls: 92 % back in the stance at the end (on its side 92 %, on its back 96 %), median 0.48 s to get up (on its back 0.68 s); untrained 0 % from side or back. Once up it never tips again, but lifts a foot about 10 % of the time (66 % stay planted >= 90 % of the last second).",
"clips": [
{
"f": "r88_r88_recover.mp4",
"cap": "r88 recover"
},
{
"f": "r88_r88_recover_slow4x.mp4",
"cap": "r88 recover slow4x"
}
]
}
]
},
{
"title": "RL omni r85 / r86 [3 legs]: faster references, travel paid",
"when": "2026-12-15 07:37",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r86 best",
"what": "[3 legs] r84 fine-tuned 600 it: along-track position freed, travel speed paid, joints looser.",
"res": "model_3497: the best three-leg walk so far. 0 falls in all 8 directions, 31-56 mm/s (mean 48, r84 24); off course mean 2.3 deg, worst 4.6 (r84 3.9 / 6.8). Servos lighter than r84: RMS <= 0.27 N m, p99 speed <= 37 %, at torque limit <= 2 %. Foot slip at the touching corner 8-37 % of travel (r84 24-69 %); worst in sideways walks (90: right foot 37 %). Joint error vs reference 0.26 rad (r84 0.15): it departs from the keyframe gait.",
"clips": [
{
"f": "r86_best_r86_dir000.mp4",
"cap": "r86 dir000"
},
{
"f": "r86_best_r86_dir045.mp4",
"cap": "r86 dir045"
},
{
"f": "r86_best_r86_dir090.mp4",
"cap": "r86 dir090"
},
{
"f": "r86_best_r86_dir135.mp4",
"cap": "r86 dir135"
},
{
"f": "r86_best_r86_dir180.mp4",
"cap": "r86 dir180"
},
{
"f": "r86_best_r86_dir225.mp4",
"cap": "r86 dir225"
},
{
"f": "r86_best_r86_dir270.mp4",
"cap": "r86 dir270"
},
{
"f": "r86_best_r86_dir315.mp4",
"cap": "r86 dir315"
}
]
},
{
"v": "X",
"name": "r85",
"what": "[3 legs] r84 fine-tuned 600 it on references time-scaled x3.2 (was x2.4).",
"res": "model_3497: 0 falls; 25-44 mm/s (mean 32); off course 225 deg -11.4 (worse). Beaten by r86.",
"clips": [
{
"f": "r85_r85_dir000.mp4",
"cap": "r85 dir000"
},
{
"f": "r85_r85_dir045.mp4",
"cap": "r85 dir045"
},
{
"f": "r85_r85_dir090.mp4",
"cap": "r85 dir090"
},
{
"f": "r85_r85_dir135.mp4",
"cap": "r85 dir135"
},
{
"f": "r85_r85_dir180.mp4",
"cap": "r85 dir180"
},
{
"f": "r85_r85_dir225.mp4",
"cap": "r85 dir225"
},
{
"f": "r85_r85_dir270.mp4",
"cap": "r85 dir270"
},
{
"f": "r85_r85_dir315.mp4",
"cap": "r85 dir315"
}
]
}
]
},
{
"title": "Biped speed ablations on r67 [2 legs] (r79-r82)",
"when": "2026-12-15 07:34",
"kind": "RL",
"versions": [
{
"v": "X",
"name": "r79 free pelvis",
"what": "[2 legs] as r77 control, plus main hip yaw (pelvis rotation) free.",
"res": "model_4695: 0 falls; top 0.454 m/s (r77 control 0.470).",
"clips": [
{
"f": "r79_free_pelvis_r79_fwd_0_35.mp4",
"cap": "r79 fwd 0.35"
},
{
"f": "r79_free_pelvis_r79_fwd_0_60.mp4",
"cap": "r79 fwd 0.60"
},
{
"f": "r79_free_pelvis_r79_fwd_0_80.mp4",
"cap": "r79 fwd 0.80"
}
]
},
{
"v": "X",
"name": "r80 crouch",
"what": "[2 legs] as r77, trunk height free from 13 cm.",
"res": "model_4695: 0 falls; top 0.447 m/s.",
"clips": [
{
"f": "r80_crouch_r80_fwd_0_35.mp4",
"cap": "r80 fwd 0.35"
},
{
"f": "r80_crouch_r80_fwd_0_60.mp4",
"cap": "r80 fwd 0.60"
},
{
"f": "r80_crouch_r80_fwd_0_80.mp4",
"cap": "r80 fwd 0.80"
}
]
},
{
"v": "X",
"name": "r81 flight",
"what": "[2 legs] as r77, flight phase allowed.",
"res": "model_4695: 0 falls; top 0.486 m/s (+3 %), still below r67 0.519.",
"clips": [
{
"f": "r81_flight_r81_fwd_0_35.mp4",
"cap": "r81 fwd 0.35"
},
{
"f": "r81_flight_r81_fwd_0_60.mp4",
"cap": "r81 fwd 0.60"
},
{
"f": "r81_flight_r81_fwd_0_80.mp4",
"cap": "r81 fwd 0.80"
}
]
},
{
"v": "X",
"name": "r82 averaged velocity",
"what": "[2 legs] as r77, tracks the velocity averaged over 0.5 s (sway and surge allowed).",
"res": "model_4695: 0 falls; top 0.485 m/s (+3 %), still below r67 0.519.",
"clips": [
{
"f": "r82_averaged_velocity_r82_fwd_0_35.mp4",
"cap": "r82 fwd 0.35"
},
{
"f": "r82_averaged_velocity_r82_fwd_0_60.mp4",
"cap": "r82 fwd 0.60"
},
{
"f": "r82_averaged_velocity_r82_fwd_0_80.mp4",
"cap": "r82 fwd 0.80"
}
]
}
]
},
{
"title": "RL omni r84 [3 legs]: loop start fixed for 135 / 225",
"when": "2026-12-15 01:57",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r84",
"what": "[3 legs] r62 model_2499 fine-tuned 400 it after re-picking the looped cycle of the 135 and 225 references (loop_from_step 13). One clip per direction, 16 robots, 40 s.",
"res": "model_2898: 0/16 falls in all 8 directions, 17.6-30.9 mm/s (mean 24.4, r62 21.2). Off course: 45 -4.2 deg (r62 +8.5), 225 -2.5 (r62 -6.7); mean 3.9 deg (r62 3.8): 180 (-6.8) and 90 (+6.2) are now the worst. Diagonals 45/315 follow the reference pose loosely (joint error 0.31 rad, others 0.1).",
"clips": [
{
"f": "r84_r84_dir000.mp4",
"cap": "r84 dir000"
},
{
"f": "r84_r84_dir045.mp4",
"cap": "r84 dir045"
},
{
"f": "r84_r84_dir090.mp4",
"cap": "r84 dir090"
},
{
"f": "r84_r84_dir135.mp4",
"cap": "r84 dir135"
},
{
"f": "r84_r84_dir180.mp4",
"cap": "r84 dir180"
},
{
"f": "r84_r84_dir225.mp4",
"cap": "r84 dir225"
}
]
}
]
},
{
"title": "Biped speed ablations on r67 [2 legs] (r77, r78)",
"when": "2026-12-15 01:53",
"kind": "RL",
"versions": [
{
"v": "X",
"name": "r77 control",
"what": "[2 legs] r67 model_3896 fine-tuned 800 it, commands up to 1.0 m/s, nothing else changed: the baseline for r78-r82.",
"res": "model_4695: 0 falls; top 0.470 m/s at cmd 0.6 (r67 0.519): commands out of reach make it slower. 4.3 steps/s, 10.8 cm steps.",
"clips": [
{
"f": "r77_control_r77_1_forward_0_35.mp4",
"cap": "r77 1 forward 0.35"
},
{
"f": "r77_control_r77_2_forward_0_60.mp4",
"cap": "r77 2 forward 0.60"
},
{
"f": "r77_control_r77_3_forward_0_80.mp4",
"cap": "r77 3 forward 0.80"
}
]
},
{
"v": "X",
"name": "r78 lean 25",
"what": "[2 legs] as r77, plus the trunk may pitch nose-down up to 25 deg without cost.",
"res": "model_4695: 0 falls; top 0.468 m/s, same as the control. It did not use the freedom: mean pitch 8.4 deg (r77 7.3).",
"clips": [
{
"f": "r78_lean_25_r78_1_forward_0_35.mp4",
"cap": "r78 1 forward 0.35"
},
{
"f": "r78_lean_25_r78_2_forward_0_60.mp4",
"cap": "r78 2 forward 0.60"
},
{
"f": "r78_lean_25_r78_3_forward_0_80.mp4",
"cap": "r78 3 forward 0.80"
}
]
}
]
},
{
"title": "Biped speed ablations on r64 [2 legs] (r69-r71)",
"when": "2026-12-15 00:29",
"kind": "RL",
"versions": [
{
"v": "X",
"name": "r69 control",
"what": "[2 legs] r64 model_3097 fine-tuned 800 it, commands up to 1.0 m/s, 0.8 Hz clock, joint speed limit 3 rad/s.",
"res": "model_3896: 0 falls; top 0.348 m/s at cmd 0.5, then slower (1.0 -> 0.234). Commands alone do not add speed.",
"clips": [
{
"f": "r69_control_r69_1_forward_0_35.mp4",
"cap": "r69 1 forward 0.35"
},
{
"f": "r69_control_r69_2_forward_0_60.mp4",
"cap": "r69 2 forward 0.60"
},
{
"f": "r69_control_r69_3_forward_0_80.mp4",
"cap": "r69 3 forward 0.80"
}
]
},
{
"v": "X",
"name": "r70 clock 1.6 Hz",
"what": "[2 legs] as r69, gait clock 1.6 Hz (each foot; about 3.2 steps/s in all).",
"res": "model_3896: 0 falls; top 0.330 m/s. It followed the clock at 3.3 steps/s, slower than the 4.1 r64 chose itself; tail foot roll held at its torque limit.",
"clips": [
{
"f": "r70_clock_1_6_hz_r70_1_forward_0_35.mp4",
"cap": "r70 1 forward 0.35"
},
{
"f": "r70_clock_1_6_hz_r70_2_forward_0_60.mp4",
"cap": "r70 2 forward 0.60"
},
{
"f": "r70_clock_1_6_hz_r70_3_forward_0_80.mp4",
"cap": "r70 3 forward 0.80"
}
]
},
{
"v": "V",
"name": "r71 joint speed 9",
"what": "[2 legs] as r69, joint speed penalty only above 9 rad/s (was 3).",
"res": "model_3896: 0 falls; top 0.497 m/s (r69 0.348): the joint speed cap was a real limit. Hip pitch at 69 % of no-load speed, knee RMS 0.47 N m (continuous rating 0.35).",
"clips": [
{
"f": "r71_joint_speed_9_r71_1_forward_0_35.mp4",
"cap": "r71 1 forward 0.35"
},
{
"f": "r71_joint_speed_9_r71_2_forward_0_60.mp4",
"cap": "r71 2 forward 0.60"
},
{
"f": "r71_joint_speed_9_r71_3_forward_0_80.mp4",
"cap": "r71 3 forward 0.80"
}
]
}
]
},
{
"title": "Keyboard demo: all skills with an if-else supervisor",
"when": "2026-12-15 00:00",
"kind": "Scripted",
"versions": [
{
"v": "V",
"name": "chita_play",
"what": "train/scripts/chita_play.py (and Y:\\octo\\chita_play.zip): the four skills (r91 recover / stand on three legs, r86 three-leg walk, r92 stand-up, r67 two-leg walk) rebuilt in plain MuJoCo with the training servo model; each skill's observation and action mapping checked against the training env (error < 2e-6). Hold W A S D (or arrows) to move, U to stand up, falls caught automatically; an obstacle field (bumps, blocks, 20 deg slopes, waves, stairs up and down) on keys 1-7.",
"res": "Runs on a laptop CPU (1.8 ms per control step). Keys are read from the physical key state (X11 / Windows / macOS): an input method (ibus, Telex) and key auto-repeat broke key events. On the obstacle field the flat-trained walks get through bumps, blocks, slopes and waves with stumbles, fall on the way down the stairs and cannot climb them.",
"clips": []
}
]
},
{
"title": "Stand-up r68 [3 -> 2 legs]: from three legs to two",
"when": "2026-12-14 21:51",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r68",
"what": "[3 -> 2 legs] stand-up V2 from scratch, 1500 it: tail down after the 2 s ramp costs -10, two feet down with the tail up pays +4.",
"res": "model_1499: stands up on two legs every time, 0 falls, tail off the ground after the ramp. The tail ends swung to one side, not straight back (r83 addresses this).",
"clips": [
{
"f": "r68_r68_2_stand.mp4",
"cap": "r68 2 stand"
}
]
}
]
},
{
"title": "Biped r67 [2 legs]: 1.2 Hz clock, joint speed to 6 rad/s",
"when": "2026-12-14 21:46",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r67",
"what": "[2 legs] r64 model_3097 fine-tuned 800 it: gait clock 1.2 Hz, joint speed penalty above 6 rad/s, commands to 0.6 m/s.",
"res": "model_3896: 0 falls; top 0.519 m/s at cmd 0.8 (r64 0.370), the fastest two-leg walk so far. At 0.6: 4.7 steps/s, 10.6 cm steps, no flight, joints at 68 % of no-load speed, knee RMS 0.45 N m. Overshoots slow, backward and sideways commands.",
"clips": [
{
"f": "r67_r67_4_forward_0_35.mp4",
"cap": "r67 4 forward 0.35"
},
{
"f": "r67_r67_6_forward_0_60.mp4",
"cap": "r67 6 forward 0.60"
},
{
"f": "r67_r67_7_forward_0_80.mp4",
"cap": "r67 7 forward 0.80"
}
]
}
]
},
{
"title": "Biped r64/r65 [2 legs]: commands to 0.6 / 0.8",
"when": "2026-12-13 16:37",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r64",
"what": "[2 legs] r63 model_2298 fine-tuned 800 it with forward commands up to 0.6 m/s.",
"res": "model_3097: 0 falls; top 0.370 m/s at cmd 0.5; faster commands make it slower (0.8 -> 0.304). Servos far from their limits.",
"clips": [
{
"f": "r64_r64_4_forward_0_35.mp4",
"cap": "r64 4 forward 0.35"
},
{
"f": "r64_r64_5_forward_0_50.mp4",
"cap": "r64 5 forward 0.50"
},
{
"f": "r64_r64_6_forward_0_60.mp4",
"cap": "r64 6 forward 0.60"
},
{
"f": "r64_r64_7_forward_0_80.mp4",
"cap": "r64 7 forward 0.80"
}
]
},
{
"v": "X",
"name": "r65",
"what": "[2 legs] as r64 with commands up to 0.8 m/s.",
"res": "model_3097: 0 falls; top 0.336 m/s, worse than r64: too far a target.",
"clips": [
{
"f": "r65_r65_4_forward_0_35.mp4",
"cap": "r65 4 forward 0.35"
},
{
"f": "r65_r65_5_forward_0_50.mp4",
"cap": "r65 5 forward 0.50"
},
{
"f": "r65_r65_6_forward_0_60.mp4",
"cap": "r65 6 forward 0.60"
},
{
"f": "r65_r65_7_forward_0_80.mp4",
"cap": "r65 7 forward 0.80"
}
]
}
]
},
{
"title": "Biped r63: faster two-leg walk",
"when": "2026-12-13 13:56",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r63",
"what": "r57 fine-tuned 800 it with forward commands up to 0.35 m/s from the start (r57 never reached its 0.20 stage). Each clip: one command, 16 robots.",
"res": "0 falls in all 10 scenarios. Forward 0.30 -> 0.304 m/s, 0.35 -> 0.345 m/s; backward and sideways still overshoot (sideways 0.05 -> 0.206).",
"clips": [
{
"f": "r63_r63_1_forward_0_12.mp4",
"cap": "r63 1 forward 0.12"
},
{
"f": "r63_r63_2_forward_0_20.mp4",
"cap": "r63 2 forward 0.20"
},
{
"f": "r63_r63_3_forward_0_30.mp4",
"cap": "r63 3 forward 0.30"
},
{
"f": "r63_r63_4_forward_0_35.mp4",
"cap": "r63 4 forward 0.35"
},
{
"f": "r63_r63_5_backward_0_08.mp4",
"cap": "r63 5 backward 0.08"
},
{
"f": "r63_r63_6_sideways_0_05.mp4",
"cap": "r63 6 sideways 0.05"
},
{
"f": "r63_r63_7_turn_left_0_5.mp4",
"cap": "r63 7 turn left 0.5"
},
{
"f": "r63_r63_8_turn_right_0_5.mp4",
"cap": "r63 8 turn right 0.5"
},
{
"f": "r63_r63_9_arc_0_10_and_0_4.mp4",
"cap": "r63 9 arc 0.10 and 0.4"
},
{
"f": "r63_r63_10_stand.mp4",
"cap": "r63 10 stand"
}
]
}
]
},
{
"title": "RL omni r62: loop start fixed",
"when": "2026-12-13 13:21",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r62",
"what": "r61 fine-tuned 600 it after picking a better looped cycle in the 0, 45 and 315 references (loop_from_step).",
"res": "Best at 2499: 0 falls and >= 90 % lifts in all 8 directions, 16.6-28.7 mm/s (mean 21.2), mean 3.8 deg off course. Last checkpoint: falls 0/16, 21.9 cm forward of -42.6, drift 37.9 cm, joint error 0.164 rad, lifts left 99 / right 97 / tail 100 %.",
"clips": [
{
"f": "r62_model_2100_walk.mp4",
"cap": "iteration 2100: falls 0/16, 9.4 cm forward of -5.0, drift 63.9 cm, joint error 0.153 rad, lifts left 99 / right 97 / tail 99 %"
},
{
"f": "r62_model_2200_walk.mp4",
"cap": "iteration 2200"
},
{
"f": "r62_model_2300_walk.mp4",
"cap": "iteration 2300: falls 0/16, -52.6 cm forward of -82.5, drift 32.6 cm, joint error 0.131 rad, lifts left 99 / right 98 / tail 100 %"
},
{
"f": "r62_model_2400_walk.mp4",
"cap": "iteration 2400: falls 0/16, 21.9 cm forward of -42.6, drift 37.9 cm, joint error 0.164 rad, lifts left 99 / right 97 / tail 100 %"
},
{
"f": "r62_model_2499_walk.mp4",
"cap": "iteration 2499"
}
]
}
]
},
{
"title": "RL omni r60: references x1.6",
"when": "2026-12-13 11:48",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r60",
"what": "r58 fine-tuned 600 it on the direction references time-scaled x1.6.",
"res": "Random directions: 0/16, mean 51.5 cm in 40 s (~13 mm/s), trunk +1 deg, lifts 90/98/100 %. Last checkpoint: falls 0/16, -9.5 cm forward of -7.7, drift 30.6 cm, joint error 0.153 rad, lifts left 90 / right 98 / tail 100 %.",
"clips": [
{
"f": "r60_model_1200_walk.mp4",
"cap": "iteration 1200: falls 0/16, -14.9 cm forward of -7.7, drift 29.3 cm, joint error 0.202 rad, lifts left 91 / right 88 / tail 99 %"
},
{
"f": "r60_model_1300_walk.mp4",
"cap": "iteration 1300: falls 0/16, 9.2 cm forward of 50.7, drift 28.5 cm, joint error 0.261 rad, lifts left 87 / right 84 / tail 100 %"
},
{
"f": "r60_model_1400_walk.mp4",
"cap": "iteration 1400: falls 0/16, -13.7 cm forward of -27.6, drift 29.5 cm, joint error 0.225 rad, lifts left 86 / right 89 / tail 100 %"
},
{
"f": "r60_model_1500_walk.mp4",
"cap": "iteration 1500: falls 0/16, 7.5 cm forward of 52.9, drift 29.0 cm, joint error 0.368 rad, lifts left 79 / right 79 / tail 99 %"
},
{
"f": "r60_model_1599_walk.mp4",
"cap": "iteration 1599: falls 0/16, -9.5 cm forward of -7.7, drift 30.6 cm, joint error 0.153 rad, lifts left 90 / right 98 / tail 100 %"
}
]
}
]
},
{
"title": "RL omni r61: references x2.4",
"when": "2026-12-13 11:48",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r61",
"what": "r60 fine-tuned 600 it on the direction references time-scaled x2.4 (tri_walk x1.5 falls in 5 of 8 directions).",
"res": "Best at 1900: 0/16 in every direction, ~20 mm/s on average; sideways/backward 25-29 mm/s, forward 16 mm/s (6 deg right); forward diagonals 45/315 only 5-9 mm/s, one front foot lifts 16 %. Last checkpoint: falls 0/16, -19.1 cm forward of -82.5, drift 34.9 cm, joint error 0.313 rad, lifts left 89 / right 83 / tail 99 %.",
"clips": [
{
"f": "r61_model_1800_walk.mp4",
"cap": "iteration 1800: falls 0/16, -29.0 cm forward of -5.0, drift 45.5 cm, joint error 0.184 rad, lifts left 94 / right 94 / tail 99 %"
},
{
"f": "r61_model_1900_walk.mp4",
"cap": "iteration 1900"
},
{
"f": "r61_model_2000_walk.mp4",
"cap": "iteration 2000: falls 0/16, -17.1 cm forward of -42.6, drift 39.3 cm, joint error 0.357 rad, lifts left 72 / right 92 / tail 99 %"
},
{
"f": "r61_model_2100_walk.mp4",
"cap": "iteration 2100: falls 0/16, -23.5 cm forward of -42.6, drift 34.5 cm, joint error 0.225 rad, lifts left 93 / right 88 / tail 99 %"
},
{
"f": "r61_model_2198_walk.mp4",
"cap": "iteration 2198: falls 0/16, -19.1 cm forward of -82.5, drift 34.9 cm, joint error 0.313 rad, lifts left 89 / right 83 / tail 99 %"
}
]
}
]
},
{
"title": "RL omni r58: eight directions, body heading held",
"when": "2026-12-13 10:38",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r58",
"what": "New MultiWalkCommand: one tri_walk --dir reference per 45 deg (135/270/315 mirrored), one per episode, travel direction observed. 1000 it from scratch.",
"res": "Random directions: 0/16 falls, 22-40 cm in 40 s (6-10 mm/s), trunk +2 deg. Direction 0: 23.6 of 26.1 cm, drift 2.8 cm. Slow because the direction references are x1. Last checkpoint: falls 0/16, 0.4 cm forward of 30.5, drift 16.9 cm, joint error 0.240 rad, lifts left 80 / right 86 / tail 99 %.",
"clips": [
{
"f": "r58_model_500_walk.mp4",
"cap": "iteration 500: falls 0/16, 2.2 cm forward of -3.8, drift 15.3 cm, joint error 0.392 rad, lifts left 68 / right 58 / tail 99 %"
},
{
"f": "r58_model_800_walk.mp4",
"cap": "iteration 800: falls 0/16, 0.4 cm forward of 30.5, drift 16.9 cm, joint error 0.240 rad, lifts left 80 / right 86 / tail 99 %"
}
]
}
]
},
{
"title": "RL V11 r59: uneven ground",
"when": "2026-12-13 09:36",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r59",
"what": "r56 checkpoint 1200 fine-tuned 500 it on uneven ground (bumps up to 8 mm), RunPod A4500.",
"res": "Best at 1500: 0/16, 66.6 cm (~17 mm/s), drift 4.5 cm, trunk +1 deg, lifts 95/93/93 %. Other checkpoints 0-3 falls. Last checkpoint: falls 0/16, 59.0 cm forward of 70.8, drift 10.4 cm, joint error 0.104 rad, lifts left 90 / right 87 / tail 85 %.",
"clips": [
{
"f": "r59_model_1300_walk.mp4",
"cap": "iteration 1300: falls 3/16, 78.8 cm forward of 70.8, drift 4.2 cm, joint error 0.104 rad, lifts left 94 / right 96 / tail 89 %"
},
{
"f": "r59_model_1400_walk.mp4",
"cap": "iteration 1400: falls 2/16, 63.4 cm forward of 70.8, drift 5.0 cm, joint error 0.104 rad, lifts left 86 / right 87 / tail 85 %"
},
{
"f": "r59_model_1500_walk.mp4",
"cap": "iteration 1500: falls 0/16, 66.6 cm forward of 70.8, drift 4.5 cm, joint error 0.098 rad, lifts left 95 / right 93 / tail 93 %"
},
{
"f": "r59_model_1600_walk.mp4",
"cap": "iteration 1600: falls 3/16, 56.5 cm forward of 69.3, drift 7.7 cm, joint error 0.106 rad, lifts left 79 / right 78 / tail 86 %"
},
{
"f": "r59_model_1699_walk.mp4",
"cap": "iteration 1699: falls 0/16, 59.0 cm forward of 70.8, drift 10.4 cm, joint error 0.104 rad, lifts left 90 / right 87 / tail 85 %"
}
]
}
]
},
{
"title": "Biped r57: two legs, tail up",
"when": "2026-12-13 08:55",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r57",
"what": "Velocity-command biped task on the 5-servo tail model, 1500 it from scratch, RunPod A4500. Each clip: one command, 16 robots.",
"res": "0 falls in every scenario. Forward command 0.20 m/s -> 0.210 m/s measured (0.12 -> 0.160); backward and sideways overshoot (sideways 0.05 -> 0.265, heading drifts 20 deg); turns 0.68-0.73 rad/s for 0.5.",
"clips": [
{
"f": "r57_r57_1_forward_0_12.mp4",
"cap": "r57 1 forward 0.12"
},
{
"f": "r57_r57_2_forward_0_20.mp4",
"cap": "r57 2 forward 0.20"
},
{
"f": "r57_r57_3_backward_0_08.mp4",
"cap": "r57 3 backward 0.08"
},
{
"f": "r57_r57_4_sideways_0_05.mp4",
"cap": "r57 4 sideways 0.05"
},
{
"f": "r57_r57_5_turn_left_0_5.mp4",
"cap": "r57 5 turn left 0.5"
},
{
"f": "r57_r57_6_turn_right_0_5.mp4",
"cap": "r57 6 turn right 0.5"
},
{
"f": "r57_r57_7_arc_0_10_and_0_4.mp4",
"cap": "r57 7 arc 0.10 and 0.4"
},
{
"f": "r57_r57_8_stand.mp4",
"cap": "r57 8 stand"
}
]
}
]
},
{
"title": "RL V11 r56: squared sideways cost",
"when": "2026-12-13 04:12",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r56",
"what": "r55 + lateral_sq -50 (sideways error across the walk, squared), 500 it on Vast RTX 2060S.",
"res": "Best at 1200: 0/16, 77.3 cm in 40 s (~19 mm/s), drift 6.2 cm (r55 11), trunk +2 deg, right foot lifts 100 % (r55 58 %). Last checkpoint: falls 0/16, 74.8 cm forward of 70.8, drift 10.4 cm, joint error 0.076 rad, lifts left 96 / right 100 / tail 100 %.",
"clips": [
{
"f": "r56_model_1100_walk.mp4",
"cap": "iteration 1100: falls 0/16, 74.1 cm forward of 70.8, drift 13.7 cm, joint error 0.114 rad, lifts left 96 / right 58 / tail 100 %"
},
{
"f": "r56_model_1200_walk.mp4",
"cap": "iteration 1200: falls 0/16, 77.3 cm forward of 70.8, drift 6.2 cm, joint error 0.088 rad, lifts left 98 / right 100 / tail 100 %"
},
{
"f": "r56_model_1300_walk.mp4",
"cap": "iteration 1300: falls 0/16, 69.0 cm forward of 70.8, drift 16.0 cm, joint error 0.082 rad, lifts left 98 / right 100 / tail 100 %"
},
{
"f": "r56_model_1400_walk.mp4",
"cap": "iteration 1400: falls 0/16, 76.0 cm forward of 70.8, drift 8.8 cm, joint error 0.077 rad, lifts left 100 / right 100 / tail 100 %"
},
{
"f": "r56_model_1499_walk.mp4",
"cap": "iteration 1499: falls 0/16, 74.8 cm forward of 70.8, drift 10.4 cm, joint error 0.076 rad, lifts left 96 / right 100 / tail 100 %"
}
]
}
]
},
{
"title": "RL V10 r54/r55: heading error observed",
"when": "2026-12-13 02:34",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r55",
"what": "The policy sees its heading error (IMU yaw since the start minus the plan) as (sin, cos). r55: reference x1.6.",
"res": "Heading held: every robot within 1-2 deg of the reference. About 20 mm/s, but it crabs 11 cm to the left. Last checkpoint: falls 0/16, 78.7 cm forward of 70.8, drift 11.0 cm, joint error 0.114 rad, lifts left 98 / right 58 / tail 100 %.",
"clips": [
{
"f": "r55_model_500_walk.mp4",
"cap": "iteration 500: falls 0/16, 67.4 cm forward of 70.8, drift 13.0 cm, joint error 0.203 rad, lifts left 99 / right 58 / tail 100 %"
},
{
"f": "r55_model_800_walk.mp4",
"cap": "iteration 800: falls 0/16, 72.6 cm forward of 70.8, drift 6.0 cm, joint error 0.128 rad, lifts left 100 / right 58 / tail 99 %"
},
{
"f": "r55_model_1000_walk.mp4",
"cap": "iteration 1000: falls 0/16, 78.7 cm forward of 70.8, drift 11.0 cm, joint error 0.114 rad, lifts left 98 / right 58 / tail 100 %"
}
]
}
]
},
{
"title": "Large triangle, planned from the measured heading",
"when": "2026-12-13 02:20",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "V",
"name": "tri3fb_still",
"what": "Triangle with 540 mm sides, each step planned from the measured trunk heading (--heading-fb 5), ILC 1 try.",
"res": "no fall, 252 s; 81 steps; -17 mm forward (-0.1 mm/s); 49/81 lifts >= 8 mm; drift +2 mm; yaw +3.0 deg; stance slip 18.7 mm/step; tail lifts 16, 0, 0, 0, 0, 1, 0, 0 ... mm.",
"clips": [
{
"f": "tw_tri3fb_still.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Paths with the body heading fixed (triangle, circle)",
"when": "2026-12-13 01:35",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "V",
"name": "circle",
"what": "Full circle: travel direction 0 -> 330 deg in 30 deg steps, 3 steps each, body heading fixed.",
"res": "no fall, 119 s; 36 steps; -41 mm forward (-0.3 mm/s); 26/36 lifts >= 8 mm; drift -3 mm; yaw -1.3 deg; stance slip 16.6 mm/step; tail lifts 16, 1, 3, 16, 8, 1, 1, 1 ... mm.",
"clips": [
{
"f": "tw_circle.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "circle_still",
"what": "Same circle, still high camera.",
"res": "no fall, 119 s; 36 steps; -41 mm forward (-0.3 mm/s); 26/36 lifts >= 8 mm; drift -3 mm; yaw -1.3 deg; stance slip 16.6 mm/step; tail lifts 16, 1, 3, 16, 8, 1, 1, 1 ... mm.",
"clips": [
{
"f": "tw_circle_still.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "circle_top",
"what": "Same circle, top view.",
"res": "no fall, 119 s; 36 steps; -41 mm forward (-0.3 mm/s); 26/36 lifts >= 8 mm; drift -3 mm; yaw -1.3 deg; stance slip 16.6 mm/step; tail lifts 16, 1, 3, 16, 8, 1, 1, 1 ... mm.",
"clips": [
{
"f": "tw_circle_top.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "tri3_still",
"what": "Triangle with 540 mm sides (27 steps each), still camera, open-loop heading.",
"res": "fell after 190 s; 60 steps; 156 mm forward (0.8 mm/s); 44/60 lifts >= 8 mm; drift +300 mm; yaw +13.9 deg; stance slip 16.6 mm/step; tail lifts 16, 1, 0, 0, 0, 1, 0, 0 ... mm.",
"clips": [
{
"f": "tw_tri3_still.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "tri_left",
"what": "Triangle 0 -> 120 -> 240 deg, 9 steps per side (about 180 mm), body heading fixed.",
"res": "no fall, 83 s; 27 steps; -18 mm forward (-0.2 mm/s); 18/27 lifts >= 8 mm; drift -7 mm; yaw +2.9 deg; stance slip 16.1 mm/step; tail lifts 16, 1, 0, 16, 3, 4, 1, 2 ... mm.",
"clips": [
{
"f": "tw_tri_left.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "tri_left_top",
"what": "Same triangle, top view.",
"res": "no fall, 83 s; 27 steps; -18 mm forward (-0.2 mm/s); 18/27 lifts >= 8 mm; drift -7 mm; yaw +2.9 deg; stance slip 16.1 mm/step; tail lifts 16, 1, 0, 16, 3, 4, 1, 2 ... mm.",
"clips": [
{
"f": "tw_tri_left_top.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "tri_right_top",
"what": "Triangle 0 -> 240 -> 120 deg, top view.",
"res": "no fall, 82 s; 27 steps; -33 mm forward (-0.4 mm/s); 21/27 lifts >= 8 mm; drift -29 mm; yaw -2.9 deg; stance slip 14.1 mm/step; tail lifts 16, 1, 0, 1, 2, 16, 10, 17 mm.",
"clips": [
{
"f": "tw_tri_right_top.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "tri_still",
"what": "Triangle 0 -> 120 -> 240 deg, still high camera with the path drawn.",
"res": "no fall, 83 s; 27 steps; -18 mm forward (-0.2 mm/s); 18/27 lifts >= 8 mm; drift -7 mm; yaw +2.9 deg; stance slip 16.1 mm/step; tail lifts 16, 1, 0, 16, 3, 4, 1, 2 ... mm.",
"clips": [
{
"f": "tw_tri_still.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Eight travel directions, body heading fixed",
"when": "2026-12-13 00:38",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "V",
"name": "dir0",
"what": "Stride 60 mm, travel direction 0 deg from the body heading (body does not turn), lift margin 12 mm, knee pull 0.3, 40 s.",
"res": "no fall, 42 s; 13 steps; 256 mm forward (6.1 mm/s); 9/13 lifts >= 8 mm; drift -19 mm; yaw -0.0 deg; stance slip 12.0 mm/step; tail lifts 16, 1, 0, 0, 0 mm.",
"clips": [
{
"f": "tw_dir0.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "dir120",
"what": "Stride 60 mm, travel direction 120 deg from the body heading (body does not turn), lift margin 12 mm, knee pull 0.3, 40 s.",
"res": "no fall, 42 s; 13 steps; -154 mm forward (-3.7 mm/s); 9/13 lifts >= 8 mm; drift +201 mm; yaw -2.2 deg; stance slip 18.3 mm/step; tail lifts 2, 3, 8, 1 mm.",
"clips": [
{
"f": "tw_dir120.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "dir180",
"what": "Stride 60 mm, travel direction 180 deg from the body heading (body does not turn), lift margin 12 mm, knee pull 0.3, 40 s.",
"res": "no fall, 42 s; 12 steps; -177 mm forward (-4.3 mm/s); 6/12 lifts >= 8 mm; drift -9 mm; yaw +1.3 deg; stance slip 16.6 mm/step; tail lifts 1, 5, 2, 4, 5 mm.",
"clips": [
{
"f": "tw_dir180.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "dir240",
"what": "Stride 60 mm, travel direction 240 deg from the body heading (body does not turn), lift margin 12 mm, knee pull 0.3, 40 s.",
"res": "no fall, 42 s; 13 steps; -144 mm forward (-3.5 mm/s); 9/13 lifts >= 8 mm; drift -213 mm; yaw +1.7 deg; stance slip 18.4 mm/step; tail lifts 1, 1, 16, 2 mm.",
"clips": [
{
"f": "tw_dir240.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "dir270",
"what": "Stride 60 mm, travel direction 270 deg from the body heading (body does not turn), lift margin 12 mm, knee pull 0.3, 40 s.",
"res": "no fall, 42 s; 12 steps; -27 mm forward (-0.7 mm/s); 8/12 lifts >= 8 mm; drift -176 mm; yaw +2.1 deg; stance slip 17.5 mm/step; tail lifts 0, 1, 1, 0 mm.",
"clips": [
{
"f": "tw_dir270.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "dir300",
"what": "Stride 60 mm, travel direction 300 deg from the body heading (body does not turn), lift margin 12 mm, knee pull 0.3, 40 s.",
"res": "no fall, 41 s; 13 steps; 115 mm forward (2.8 mm/s); 9/13 lifts >= 8 mm; drift -158 mm; yaw -0.5 deg; stance slip 13.5 mm/step; tail lifts 14, 2, 5, 3 mm.",
"clips": [
{
"f": "tw_dir300.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "dir60",
"what": "Stride 60 mm, travel direction 60 deg from the body heading (body does not turn), lift margin 12 mm, knee pull 0.3, 40 s.",
"res": "no fall, 42 s; 14 steps; 139 mm forward (3.3 mm/s); 11/14 lifts >= 8 mm; drift +200 mm; yaw -1.0 deg; stance slip 18.5 mm/step; tail lifts 14, 2, 16, 1, 9 mm.",
"clips": [
{
"f": "tw_dir60.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "dir90",
"what": "Stride 60 mm, travel direction 90 deg from the body heading (body does not turn), lift margin 12 mm, knee pull 0.3, 40 s.",
"res": "no fall, 42 s; 13 steps; 33 mm forward (0.8 mm/s); 9/13 lifts >= 8 mm; drift +213 mm; yaw -0.5 deg; stance slip 21.3 mm/step; tail lifts 2, 1, 12, 7 mm.",
"clips": [
{
"f": "tw_dir90.mp4",
"cap": ""
}
]
}
]
},
{
"title": "RL r51/r52: faster references",
"when": "2026-12-13 00:37",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r52",
"what": "r51: reference x1.3 from r39; r52: reference x1.6 from r50.",
"res": "r52 at 1900: about 17 mm/s, drift 5 cm, trunk -9 deg; later checkpoints turn more. Last checkpoint: falls 0/16, 67.6 cm forward of 70.8, drift 14.2 cm, joint error 0.068 rad, lifts left 99 / right 100 / tail 100 %.",
"clips": [
{
"f": "r52_model_1800_walk.mp4",
"cap": "iteration 1800: falls 0/16, 64.0 cm forward of 70.8, drift 9.1 cm, joint error 0.075 rad, lifts left 95 / right 100 / tail 100 %"
},
{
"f": "r52_model_1900_walk.mp4",
"cap": "iteration 1900: falls 0/16, 68.0 cm forward of 70.8, drift 5.0 cm, joint error 0.071 rad, lifts left 99 / right 100 / tail 100 %"
},
{
"f": "r52_model_1998_walk.mp4",
"cap": "iteration 1998: falls 0/16, 67.6 cm forward of 70.8, drift 14.2 cm, joint error 0.068 rad, lifts left 99 / right 100 / tail 100 %"
}
]
}
]
},
{
"title": "RL spin r48: clockwise on the mirrored reference",
"when": "2026-12-13 00:02",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r48",
"what": "Spin-V2 (squared heading cost) on the counter-clockwise reference mirrored left/right.",
"res": "Turns -134 deg (reference -129), 0 falls: both directions now match. Last checkpoint: falls 0/16, -3.0 cm forward of -0.5, drift 9.3 cm, joint error 0.051 rad, lifts left 97 / right 98 / tail 100 %.",
"clips": [
{
"f": "r48_model_200_walk.mp4",
"cap": "iteration 200: falls 0/16, 0.9 cm forward of -0.5, drift 7.1 cm, joint error 0.292 rad, lifts left 0 / right 5 / tail 49 %"
},
{
"f": "r48_model_500_walk.mp4",
"cap": "iteration 500: falls 0/16, -0.7 cm forward of -0.5, drift 9.2 cm, joint error 0.082 rad, lifts left 96 / right 25 / tail 97 %"
},
{
"f": "r48_model_800_walk.mp4",
"cap": "iteration 800: falls 0/16, -2.9 cm forward of -0.5, drift 6.8 cm, joint error 0.055 rad, lifts left 97 / right 95 / tail 100 %"
},
{
"f": "r48_model_1000_walk.mp4",
"cap": "iteration 1000: falls 0/16, -3.0 cm forward of -0.5, drift 9.3 cm, joint error 0.051 rad, lifts left 97 / right 98 / tail 100 %"
}
]
}
]
},
{
"title": "RL r49: symmetrised reference from scratch",
"when": "2026-12-13 00:01",
"kind": "RL",
"versions": [
{
"v": "X",
"name": "r49",
"what": "V8 on the symmetrised x1.5 reference (a cycle followed by its mirror), from scratch.",
"res": "Over 40 s: trunk -47 deg, drift 9.9 cm. Last checkpoint: falls 0/16, 35.8 cm forward of 37.6, drift 9.9 cm, joint error 0.093 rad, lifts left 100 / right 95 / tail 100 %.",
"clips": [
{
"f": "r49_model_200_walk.mp4",
"cap": "iteration 200: falls 0/16, 9.8 cm forward of 26.5, drift 3.3 cm, joint error 0.295 rad, lifts left 0 / right 0 / tail 95 %"
},
{
"f": "r49_model_500_walk.mp4",
"cap": "iteration 500: falls 0/16, 21.7 cm forward of 26.5, drift 2.6 cm, joint error 0.207 rad, lifts left 23 / right 79 / tail 98 %"
},
{
"f": "r49_model_800_walk.mp4",
"cap": "iteration 800: falls 0/16, 32.0 cm forward of 26.5, drift 7.7 cm, joint error 0.129 rad, lifts left 99 / right 80 / tail 100 %"
},
{
"f": "r49_model_1000_walk.mp4",
"cap": "iteration 1000: falls 0/16, 35.8 cm forward of 37.6, drift 9.9 cm, joint error 0.093 rad, lifts left 100 / right 95 / tail 100 %"
}
]
}
]
},
{
"title": "RL r50: r39 on the symmetrised reference",
"when": "2026-12-12 23:46",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r50",
"what": "r39 fine-tuned 500 it on the symmetrised reference.",
"res": "Drift 3.5 cm, trunk -12 deg (r39 -21) at the same speed as r39 (about 11 mm/s). Last checkpoint: falls 0/16, 44.7 cm forward of 37.6, drift 3.5 cm, joint error 0.062 rad, lifts left 98 / right 100 / tail 99 %.",
"clips": [
{
"f": "r50_model_1300_walk.mp4",
"cap": "iteration 1300: falls 0/16, 25.7 cm forward of 26.5, drift 5.5 cm, joint error 0.086 rad, lifts left 96 / right 100 / tail 100 %"
},
{
"f": "r50_model_1400_walk.mp4",
"cap": "iteration 1400: falls 0/16, 24.0 cm forward of 26.5, drift 5.1 cm, joint error 0.070 rad, lifts left 96 / right 100 / tail 98 %"
},
{
"f": "r50_model_1499_walk.mp4",
"cap": "iteration 1499: falls 0/16, 44.7 cm forward of 37.6, drift 3.5 cm, joint error 0.062 rad, lifts left 98 / right 100 / tail 99 %"
}
]
}
]
},
{
"title": "RL V9 r47: loose joint tracking",
"when": "2026-12-12 23:15",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r47",
"what": "V8 + joint tracking loosened (weight 1, std 0.3).",
"res": "Drift 2.9 cm, trunk -5 deg on average (-31..+13). Last checkpoint: falls 0/16, 41.6 cm forward of 37.3, drift 2.9 cm, joint error 0.105 rad, lifts left 93 / right 100 / tail 100 %.",
"clips": [
{
"f": "r47_model_200_walk.mp4",
"cap": "iteration 200: falls 0/16, 6.2 cm forward of 37.3, drift 7.5 cm, joint error 0.291 rad, lifts left 0 / right 98 / tail 86 %"
},
{
"f": "r47_model_500_walk.mp4",
"cap": "iteration 500: falls 0/16, 49.8 cm forward of 37.3, drift 19.4 cm, joint error 0.253 rad, lifts left 91 / right 99 / tail 100 %"
},
{
"f": "r47_model_800_walk.mp4",
"cap": "iteration 800: falls 0/16, 36.4 cm forward of 37.3, drift 4.2 cm, joint error 0.139 rad, lifts left 100 / right 100 / tail 100 %"
},
{
"f": "r47_model_1000_walk.mp4",
"cap": "iteration 1000: falls 0/16, 41.6 cm forward of 37.3, drift 2.9 cm, joint error 0.105 rad, lifts left 93 / right 100 / tail 100 %"
}
]
}
]
},
{
"title": "RL spin r45/r45b: clockwise",
"when": "2026-12-12 22:52",
"kind": "RL",
"versions": [
{
"v": "X",
"name": "r45b",
"what": "Same for the clockwise reference (r45b: +500 it).",
"res": "Only -61 deg of -129: the clockwise reference drifted 50 mm per cycle and the narrow heading term went flat. Last checkpoint: falls 0/16, 1.7 cm forward of 10.2, drift 7.3 cm, joint error 0.058 rad, lifts left 98 / right 99 / tail 99 %.",
"clips": [
{
"f": "r45b_model_1300_walk.mp4",
"cap": "iteration 1300: falls 0/16, 3.7 cm forward of 10.2, drift 6.8 cm, joint error 0.067 rad, lifts left 98 / right 98 / tail 100 %"
},
{
"f": "r45b_model_1400_walk.mp4",
"cap": "iteration 1400: falls 0/16, 4.1 cm forward of 10.2, drift 7.1 cm, joint error 0.061 rad, lifts left 99 / right 99 / tail 99 %"
},
{
"f": "r45b_model_1499_walk.mp4",
"cap": "iteration 1499: falls 0/16, 1.7 cm forward of 10.2, drift 7.3 cm, joint error 0.058 rad, lifts left 98 / right 99 / tail 99 %"
}
]
}
]
},
{
"title": "RL V8 r46: squared heading cost",
"when": "2026-12-12 22:16",
"kind": "RL",
"versions": [
{
"v": "X",
"name": "r46",
"what": "V6 + heading_sq -2.0.",
"res": "Still turns -37 deg. Last checkpoint: falls 0/16, 36.3 cm forward of 37.3, drift 6.8 cm, joint error 0.050 rad, lifts left 100 / right 100 / tail 100 %.",
"clips": [
{
"f": "r46_model_200_walk.mp4",
"cap": "iteration 200: falls 0/16, 13.5 cm forward of 37.3, drift 2.3 cm, joint error 0.277 rad, lifts left 0 / right 93 / tail 99 %"
},
{
"f": "r46_model_500_walk.mp4",
"cap": "iteration 500: falls 0/16, 31.4 cm forward of 37.3, drift 5.3 cm, joint error 0.152 rad, lifts left 82 / right 100 / tail 100 %"
},
{
"f": "r46_model_800_walk.mp4",
"cap": "iteration 800: falls 0/16, 39.4 cm forward of 37.3, drift 19.1 cm, joint error 0.060 rad, lifts left 94 / right 100 / tail 100 %"
},
{
"f": "r46_model_1000_walk.mp4",
"cap": "iteration 1000: falls 0/16, 36.3 cm forward of 37.3, drift 6.8 cm, joint error 0.050 rad, lifts left 100 / right 100 / tail 100 %"
}
]
}
]
},
{
"title": "RL spin r44: counter-clockwise",
"when": "2026-12-12 22:03",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r44",
"what": "Spin-in-place imitation of tri_walk's 30 deg/cycle spin, rotating loop, 8192 envs, 1000 it.",
"res": "Turns +134 deg in 40 s (reference +129), 0 falls, every foot lifts. Last checkpoint: falls 0/16, -4.1 cm forward of -0.5, drift 8.7 cm, joint error 0.060 rad, lifts left 98 / right 96 / tail 100 %.",
"clips": [
{
"f": "r44_model_200_walk.mp4",
"cap": "iteration 200: falls 0/16, -7.6 cm forward of -0.5, drift 0.9 cm, joint error 0.387 rad, lifts left 0 / right 0 / tail 89 %"
},
{
"f": "r44_model_500_walk.mp4",
"cap": "iteration 500: falls 0/16, -5.3 cm forward of -0.5, drift 11.3 cm, joint error 0.196 rad, lifts left 98 / right 97 / tail 97 %"
},
{
"f": "r44_model_800_walk.mp4",
"cap": "iteration 800: falls 0/16, -2.4 cm forward of -0.5, drift 9.2 cm, joint error 0.069 rad, lifts left 100 / right 96 / tail 100 %"
},
{
"f": "r44_model_1000_walk.mp4",
"cap": "iteration 1000: falls 0/16, -4.1 cm forward of -0.5, drift 8.7 cm, joint error 0.060 rad, lifts left 98 / right 96 / tail 100 %"
}
]
}
]
},
{
"title": "RL V6/V7 r42, r43: heading terms",
"when": "2026-12-12 21:18",
"kind": "RL",
"versions": [
{
"v": "X",
"name": "r43",
"what": "r42: loop heading change removed, sideways width 3 cm; r43: heading weight 3, std 0.05 rad.",
"res": "Still turns -30 deg over 38 s: a narrow exp() heading term goes flat once the error is large. Last checkpoint: falls 0/16, 47.2 cm forward of 37.3, drift 10.0 cm, joint error 0.062 rad, lifts left 92 / right 100 / tail 100 %.",
"clips": [
{
"f": "r43_model_200_walk.mp4",
"cap": "iteration 200: falls 0/16, 15.5 cm forward of 37.3, drift 2.4 cm, joint error 0.315 rad, lifts left 0 / right 0 / tail 95 %"
},
{
"f": "r43_model_500_walk.mp4",
"cap": "iteration 500: falls 0/16, 28.3 cm forward of 37.3, drift 2.7 cm, joint error 0.236 rad, lifts left 0 / right 98 / tail 100 %"
},
{
"f": "r43_model_800_walk.mp4",
"cap": "iteration 800: falls 0/16, 36.5 cm forward of 37.3, drift 1.7 cm, joint error 0.110 rad, lifts left 17 / right 100 / tail 100 %"
},
{
"f": "r43_model_1000_walk.mp4",
"cap": "iteration 1000: falls 0/16, 47.2 cm forward of 37.3, drift 10.0 cm, joint error 0.062 rad, lifts left 92 / right 100 / tail 100 %"
}
]
}
]
},
{
"title": "Turning: spin in place and curved walks",
"when": "2026-12-12 20:52",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "X",
"name": "curve30_s80",
"what": "Stride 80 mm while turning 30 deg per cycle (curved walk), 60 s.",
"res": "fell after 54 s; 18 steps; -25 mm forward (-0.5 mm/s); 14/18 lifts >= 8 mm; drift +225 mm; yaw +89.1 deg; stance slip 27.2 mm/step; tail lifts 4, 1, 1, 9 mm.",
"clips": [
{
"f": "tw_curve30_s80.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "ref_spin_ccw",
"what": "Export of the 30 deg/cycle counter-clockwise spin: the reference for RL r44.",
"res": "no fall, 62 s; 19 steps; 52 mm forward (0.8 mm/s); 10/19 lifts >= 8 mm; drift -23 mm; yaw -179.9 deg; stance slip 16.5 mm/step; tail lifts 0, 0, 1, 0, 0, 3 mm.",
"clips": [
{
"f": "tw_ref_spin_ccw.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "ref_spin_cw",
"what": "Export of the 30 deg/cycle clockwise spin: the reference for RL r45.",
"res": "no fall, 62 s; 19 steps; 39 mm forward (0.6 mm/s); 11/19 lifts >= 8 mm; drift +11 mm; yaw +168.0 deg; stance slip 21.7 mm/step; tail lifts 0, 0, 1, 3, 0, 10, 0 mm.",
"clips": [
{
"f": "tw_ref_spin_cw.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "spin30",
"what": "Spin in place counter-clockwise, 30 deg per three-step cycle, lift margin 12 mm, knee pull 0.3, 60 s.",
"res": "no fall, 62 s; 19 steps; 52 mm forward (0.8 mm/s); 10/19 lifts >= 8 mm; drift -23 mm; yaw -179.9 deg; stance slip 16.5 mm/step; tail lifts 0, 0, 1, 0, 0, 3 mm.",
"clips": [
{
"f": "tw_spin30.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "spin30_x15",
"what": "Spin in place counter-clockwise, 30 deg per three-step cycle, every motion 1.5x faster, lift margin 12 mm, knee pull 0.3, 60 s.",
"res": "fell after 55 s; 26 steps; 96 mm forward (1.7 mm/s); 16/26 lifts >= 8 mm; drift +36 mm; yaw -33.3 deg; stance slip 30.2 mm/step; tail lifts 0, 0, 0, 0, 0, 8, 2, 1 ... mm.",
"clips": [
{
"f": "tw_spin30_x15.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "spin45",
"what": "Spin in place counter-clockwise, 45 deg per three-step cycle, lift margin 12 mm, knee pull 0.3, 60 s.",
"res": "fell after 35 s; 10 steps; -14 mm forward (-0.4 mm/s); 5/10 lifts >= 8 mm; drift -143 mm; yaw +90.4 deg; stance slip 60.1 mm/step; tail lifts 0, 0, 1, 1 mm.",
"clips": [
{
"f": "tw_spin45.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "spin60",
"what": "Spin in place counter-clockwise, 60 deg per three-step cycle, lift margin 12 mm, knee pull 0.3, 60 s.",
"res": "fell after 30 s; 9 steps; 149 mm forward (4.9 mm/s); 4/9 lifts >= 8 mm; drift -34 mm; yaw -41.6 deg; stance slip 68.3 mm/step; tail lifts 0, 0, 2, 26 mm.",
"clips": [
{
"f": "tw_spin60.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "spin90",
"what": "Spin in place counter-clockwise, 90 deg per three-step cycle, lift margin 12 mm, knee pull 0.3, 60 s.",
"res": "fell after 17 s; 6 steps; 16 mm forward (0.9 mm/s); 4/6 lifts >= 8 mm; drift +228 mm; yaw +87.3 deg; stance slip 72.3 mm/step; tail lifts 0, 0 mm.",
"clips": [
{
"f": "tw_spin90.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "spin_cw30",
"what": "Spin in place clockwise, 30 deg per three-step cycle, lift margin 12 mm, knee pull 0.3, 60 s.",
"res": "no fall, 62 s; 19 steps; 39 mm forward (0.6 mm/s); 11/19 lifts >= 8 mm; drift +11 mm; yaw +168.0 deg; stance slip 21.7 mm/step; tail lifts 0, 0, 1, 3, 0, 10, 0 mm.",
"clips": [
{
"f": "tw_spin_cw30.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "spin_cw30_x15",
"what": "Spin in place clockwise, 30 deg per three-step cycle, every motion 1.5x faster, lift margin 12 mm, knee pull 0.3, 60 s.",
"res": "fell after 45 s; 20 steps; -3 mm forward (-0.1 mm/s); 12/20 lifts >= 8 mm; drift +122 mm; yaw +166.1 deg; stance slip 30.2 mm/step; tail lifts 0, 0, 0, 0, 0, 1, 7 mm.",
"clips": [
{
"f": "tw_spin_cw30_x15.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "spin_cw45",
"what": "Spin in place clockwise, 45 deg per three-step cycle, lift margin 12 mm, knee pull 0.3, 60 s.",
"res": "fell after 26 s; 8 steps; 77 mm forward (3.0 mm/s); 4/8 lifts >= 8 mm; drift +95 mm; yaw -104.2 deg; stance slip 32.6 mm/step; tail lifts 0, 0, 0 mm.",
"clips": [
{
"f": "tw_spin_cw45.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "spin_cw60",
"what": "Spin in place clockwise, 60 deg per three-step cycle, lift margin 12 mm, knee pull 0.3, 60 s.",
"res": "fell after 20 s; 6 steps; 37 mm forward (1.8 mm/s); 3/6 lifts >= 8 mm; drift +123 mm; yaw -82.6 deg; stance slip 56.2 mm/step; tail lifts 0, 0, 40 mm.",
"clips": [
{
"f": "tw_spin_cw60.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "spin_cw90",
"what": "Spin in place clockwise, 90 deg per three-step cycle, lift margin 12 mm, knee pull 0.3, 60 s.",
"res": "fell after 18 s; 5 steps; -128 mm forward (-7.1 mm/s); 2/5 lifts >= 8 mm; drift -146 mm; yaw +96.7 deg; stance slip 83.5 mm/step; tail lifts 0, 6 mm.",
"clips": [
{
"f": "tw_spin_cw90.mp4",
"cap": ""
}
]
}
]
},
{
"title": "RL V4 r39s: r39 + tail twist penalty",
"when": "2026-12-12 18:54",
"kind": "RL",
"versions": [
{
"v": "X",
"name": "r39s",
"what": "r39 exactly (x1.5 reference, 8192 envs, 1000 it) plus the same tail_twist term.",
"res": "Tail twist 0.51 / 0.59 rad/s against r39's 0.59 / 0.52; still drifts right 11 cm like r39. Last checkpoint: falls 0/16, 41.7 cm forward of 37.3, drift 11.0 cm, joint error 0.048 rad, lifts left 97 / right 100 / tail 100 %.",
"clips": [
{
"f": "r39s_model_200_walk.mp4",
"cap": "iteration 200: falls 0/16, 11.4 cm forward of 37.3, drift 1.0 cm, joint error 0.263 rad, lifts left 0 / right 0 / tail 40 %"
},
{
"f": "r39s_model_500_walk.mp4",
"cap": "iteration 500: falls 0/16, 44.5 cm forward of 37.3, drift 12.7 cm, joint error 0.066 rad, lifts left 97 / right 100 / tail 99 %"
},
{
"f": "r39s_model_800_walk.mp4",
"cap": "iteration 800: falls 0/16, 40.0 cm forward of 37.3, drift 4.9 cm, joint error 0.050 rad, lifts left 98 / right 100 / tail 100 %"
},
{
"f": "r39s_model_1000_walk.mp4",
"cap": "iteration 1000: falls 0/16, 41.7 cm forward of 37.3, drift 11.0 cm, joint error 0.048 rad, lifts left 97 / right 100 / tail 100 %"
}
]
}
]
},
{
"title": "RL V4 r38s: r38 + tail twist penalty",
"when": "2026-12-12 18:53",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r38s",
"what": "r38 exactly (x1 reference, 4096 envs, 2000 it) plus tail_twist -0.05: squared speed of rear hip yaw, hip roll and T-bar roll, x1 with the tail foot down, x0.25 while it swings.",
"res": "Tail twist 0.52 / 0.56 rad/s (down / swinging) against r38's 0.58 / 0.77; drift 1.3 cm (r38 3.3); travel and lifts unchanged. Last checkpoint: falls 0/16, 27.2 cm forward of 26.0, drift 1.3 cm, joint error 0.085 rad, lifts left 100 / right 97 / tail 98 %.",
"clips": [
{
"f": "r38s_model_500_walk.mp4",
"cap": "iteration 500: falls 0/16, 26.6 cm forward of 26.0, drift 4.1 cm, joint error 0.312 rad, lifts left 45 / right 60 / tail 99 %"
},
{
"f": "r38s_model_1000_walk.mp4",
"cap": "iteration 1000: falls 0/16, 24.3 cm forward of 26.0, drift 2.8 cm, joint error 0.131 rad, lifts left 99 / right 96 / tail 99 %"
},
{
"f": "r38s_model_1500_walk.mp4",
"cap": "iteration 1500: falls 0/16, 26.8 cm forward of 26.0, drift 2.1 cm, joint error 0.099 rad, lifts left 100 / right 96 / tail 98 %"
},
{
"f": "r38s_model_2000_walk.mp4",
"cap": "iteration 2000: falls 0/16, 27.2 cm forward of 26.0, drift 1.3 cm, joint error 0.085 rad, lifts left 100 / right 97 / tail 98 %"
}
]
}
]
},
{
"title": "RL V5 r41: uneven ground",
"when": "2026-12-12 18:13",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r41",
"what": "Fine-tuned from r39 for 500 it on uneven ground: a third flat, bumps up to 8 mm on a 2.5 cm grid, waves up to 1 cm; straightened loop.",
"res": "On the same ground r39 lifts its feet 62-77 % and makes 32.9 cm with 3/16 falls; r41 lifts 92-98 % and makes 45-47 cm with 2/16 falls. Drift grows to 19.6 cm at 1499. Last checkpoint: falls 2/16, 44.8 cm forward of 37.3, drift 19.6 cm, joint error 0.071 rad, lifts left 92 / right 97 / tail 92 %.",
"clips": [
{
"f": "r41_model_1300_walk.mp4",
"cap": "iteration 1300: falls 2/16, 47.0 cm forward of 37.3, drift 11.3 cm, joint error 0.069 rad, lifts left 92 / right 98 / tail 98 %"
},
{
"f": "r41_model_1499_walk.mp4",
"cap": "iteration 1499: falls 2/16, 44.8 cm forward of 37.3, drift 19.6 cm, joint error 0.071 rad, lifts left 92 / right 97 / tail 92 %"
},
{
"f": "r41_model_1499_walk_fall.mp4",
"cap": "iteration 1499, a fall"
}
]
}
]
},
{
"title": "RL V5 r40: straightened loop",
"when": "2026-12-12 18:12",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r40",
"what": "r39's setup (x1.5 reference, 8192 envs, 1000 it) with the looped cycle's sideways travel removed.",
"res": "Drift halved (6.5 cm against r39's 11.5), still to the right; every foot lifts, 0 falls. Last checkpoint: falls 0/16, 34.7 cm forward of 37.3, drift 6.5 cm, joint error 0.047 rad, lifts left 95 / right 99 / tail 100 %.",
"clips": [
{
"f": "r40_model_200_walk.mp4",
"cap": "iteration 200: falls 0/16, 12.6 cm forward of 37.3, drift 4.4 cm, joint error 0.346 rad, lifts left 0 / right 0 / tail 98 %"
},
{
"f": "r40_model_500_walk.mp4",
"cap": "iteration 500: falls 0/16, 39.6 cm forward of 37.3, drift 9.6 cm, joint error 0.089 rad, lifts left 18 / right 99 / tail 100 %"
},
{
"f": "r40_model_800_walk.mp4",
"cap": "iteration 800: falls 0/16, 40.5 cm forward of 37.3, drift 6.2 cm, joint error 0.051 rad, lifts left 96 / right 98 / tail 100 %"
},
{
"f": "r40_model_1000_walk.mp4",
"cap": "iteration 1000: falls 0/16, 34.7 cm forward of 37.3, drift 6.5 cm, joint error 0.047 rad, lifts left 95 / right 99 / tail 100 %"
}
]
}
]
},
{
"title": "RL V4 r38: stride 80 x1 reference",
"when": "2026-12-12 16:45",
"kind": "RL",
"versions": [
{
"v": "X",
"name": "r38",
"what": "V4 on the tri_walk stride 80 x1 reference: looping cycle (walks past the reference), spawn-frame targets, tail lift x2, knock-knee penalty, friction 0.8-1.6, no base velocity in the actor; 4096 envs, 2000 it on an RTX 5090.",
"res": "Matches the reference travel with every foot lifting, tail included, but the tail leg twists a lot (user review: dropped). Last checkpoint: falls 0/16, 26.1 cm forward of 26.0, drift 2.9 cm, joint error 0.088 rad, lifts left 100 / right 97 / tail 97 %.",
"clips": [
{
"f": "r38_model_500_walk.mp4",
"cap": "iteration 500: falls 0/16, 25.8 cm forward of 26.0, drift 6.3 cm, joint error 0.250 rad, lifts left 25 / right 67 / tail 90 %"
},
{
"f": "r38_model_900_walk.mp4",
"cap": "iteration 900: falls 0/16, 27.2 cm forward of 26.0, drift 2.8 cm, joint error 0.149 rad, lifts left 99 / right 97 / tail 99 %"
},
{
"f": "r38_model_1000_walk.mp4",
"cap": "iteration 1000: falls 0/16, 26.4 cm forward of 26.0, drift 7.0 cm, joint error 0.139 rad, lifts left 100 / right 97 / tail 96 %"
},
{
"f": "r38_model_1500_walk.mp4",
"cap": "iteration 1500: falls 0/16, 33.2 cm forward of 26.0, drift 2.2 cm, joint error 0.110 rad, lifts left 100 / right 96 / tail 98 %"
},
{
"f": "r38_model_2000_walk.mp4",
"cap": "iteration 2000: falls 0/16, 26.1 cm forward of 26.0, drift 2.9 cm, joint error 0.088 rad, lifts left 100 / right 97 / tail 97 %"
}
]
}
]
},
{
"title": "RL V4 r39: stride 80 x1.5 reference",
"when": "2026-12-12 16:32",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r39",
"what": "As r38b on the x1.5 reference (8192 envs, 1000 it).",
"res": "Best walk so far (user review): about 10 mm/s, every foot lifts. All 16 robots drift right 1-22 cm, traced to the looped x1.5 cycle travelling 11.5 mm sideways per loop (fixed in V5, r40). Last checkpoint: falls 0/16, 39.4 cm forward of 37.3, drift 11.5 cm, joint error 0.046 rad, lifts left 97 / right 100 / tail 100 %.",
"clips": [
{
"f": "r39_model_200_walk.mp4",
"cap": "iteration 200: falls 0/16, 17.4 cm forward of 37.3, drift 3.0 cm, joint error 0.293 rad, lifts left 0 / right 0 / tail 93 %"
},
{
"f": "r39_model_500_walk.mp4",
"cap": "iteration 500: falls 0/16, 28.3 cm forward of 37.3, drift 17.5 cm, joint error 0.160 rad, lifts left 17 / right 99 / tail 99 %"
},
{
"f": "r39_model_800_walk.mp4",
"cap": "iteration 800: falls 0/16, 42.7 cm forward of 37.3, drift 11.2 cm, joint error 0.052 rad, lifts left 94 / right 100 / tail 100 %"
},
{
"f": "r39_model_1000_walk.mp4",
"cap": "iteration 1000: falls 0/16, 39.4 cm forward of 37.3, drift 11.5 cm, joint error 0.046 rad, lifts left 97 / right 100 / tail 100 %"
}
]
}
]
},
{
"title": "RL V4 r38b: 8192 envs",
"when": "2026-12-12 16:30",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r38b",
"what": "As r38 with 8192 envs and 1000 it (same number of samples).",
"res": "Learns faster than r38 per sample; travels 16 % farther than the reference. Last checkpoint: falls 0/16, 30.1 cm forward of 26.0, drift 2.3 cm, joint error 0.130 rad, lifts left 98 / right 99 / tail 97 %.",
"clips": [
{
"f": "r38b_model_200_walk.mp4",
"cap": "iteration 200: falls 0/16, 8.7 cm forward of 26.0, drift 4.2 cm, joint error 0.424 rad, lifts left 0 / right 0 / tail 94 %"
},
{
"f": "r38b_model_500_walk.mp4",
"cap": "iteration 500: falls 0/16, 25.1 cm forward of 26.0, drift 3.4 cm, joint error 0.224 rad, lifts left 95 / right 88 / tail 100 %"
},
{
"f": "r38b_model_800_walk.mp4",
"cap": "iteration 800: falls 0/16, 27.7 cm forward of 26.0, drift 3.4 cm, joint error 0.147 rad, lifts left 96 / right 97 / tail 99 %"
},
{
"f": "r38b_model_1000_walk.mp4",
"cap": "iteration 1000: falls 0/16, 30.1 cm forward of 26.0, drift 2.3 cm, joint error 0.130 rad, lifts left 98 / right 99 / tail 97 %"
}
]
}
]
},
{
"title": "Reference export for RL V4",
"when": "2026-12-12 15:05",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "V",
"name": "ref_s80_x1",
"what": "Export of the stride 80 mm, knee 0.3, x1 walk: the reference for RL r38.",
"res": "no fall, 62 s; 20 steps; 458 mm forward (7.4 mm/s); 11/20 lifts >= 8 mm; drift +16 mm; yaw +3.8 deg; stance slip 17.5 mm/step; tail lifts 17, 0, 1, 0, 0, 0, 0 mm.",
"clips": [
{
"f": "tw_ref_s80_x1.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Speed sweep, stride 80, knee pull 0.3",
"when": "2026-12-12 14:40",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "V",
"name": "k03s80_x1",
"what": "Stride 80 mm, knee pull 0.3 with the no-knock-knee limit, lift margin 12 mm, friction 1.3, speed 1x, 60 s.",
"res": "no fall, 62 s; 20 steps; 458 mm forward (7.4 mm/s); 11/20 lifts >= 8 mm; drift +16 mm; yaw +3.8 deg; stance slip 17.5 mm/step; tail lifts 17, 0, 1, 0, 0, 0, 0 mm.",
"clips": [
{
"f": "tw_k03s80_x1.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "k03s80_x1.25",
"what": "Stride 80 mm, knee pull 0.3 with the no-knock-knee limit, lift margin 12 mm, friction 1.3, speed 1.25x, 60 s.",
"res": "no fall, 61 s; 24 steps; 581 mm forward (9.6 mm/s); 15/24 lifts >= 8 mm; drift +12 mm; yaw +2.3 deg; stance slip 16.7 mm/step; tail lifts 17, 1, 0, 0, 1, 0, 1, 0 mm.",
"clips": [
{
"f": "tw_k03s80_x1.25.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "k03s80_x1.5",
"what": "Stride 80 mm, knee pull 0.3 with the no-knock-knee limit, lift margin 12 mm, friction 1.3, speed 1.5x, 60 s.",
"res": "no fall, 61 s; 29 steps; 750 mm forward (12.3 mm/s); 19/29 lifts >= 8 mm; drift +11 mm; yaw +1.7 deg; stance slip 14.5 mm/step; tail lifts 2, 0, 0, 3, 0, 2, 1, 22 ... mm.",
"clips": [
{
"f": "tw_k03s80_x1.5.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "k03s80_x2",
"what": "Stride 80 mm, knee pull 0.3 with the no-knock-knee limit, lift margin 12 mm, friction 1.3, speed 2x, 60 s.",
"res": "fell after 32 s; 19 steps; 265 mm forward (8.2 mm/s); 13/19 lifts >= 8 mm; drift -26 mm; yaw +69.3 deg; stance slip 51.9 mm/step; tail lifts 0, 1, 3, 9, 22, 23 mm.",
"clips": [
{
"f": "tw_k03s80_x2.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Knee direction, stride 80",
"when": "2026-12-12 14:15",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "V",
"name": "kn80_base",
"what": "Stride 80 mm, lift margin 12 mm, no knee pull, 20 s.",
"res": "no fall, 21 s; 7 steps; 148 mm forward (7.0 mm/s); 5/7 lifts >= 8 mm; drift -29 mm; yaw -0.7 deg; stance slip 13.8 mm/step; tail lifts 17, 1, 1 mm.",
"clips": [
{
"f": "tw_kn80_base.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "kn80_h50",
"what": "Stride 80 mm, lift margin 12 mm, planted feet hold their yaw (50), no knee pull, 20 s.",
"res": "no fall, 23 s; 7 steps; 109 mm forward (4.7 mm/s); 2/7 lifts >= 8 mm; drift +24 mm; yaw -2.3 deg; stance slip 20.8 mm/step; tail lifts 0, 0, 6 mm.",
"clips": [
{
"f": "tw_kn80_h50.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "kn80_k03",
"what": "Stride 80 mm, lift margin 12 mm, knee pull 0.3 + no-knock-knee limit, 20 s.",
"res": "no fall, 22 s; 7 steps; 168 mm forward (7.6 mm/s); 4/7 lifts >= 8 mm; drift -19 mm; yaw +0.6 deg; stance slip 11.8 mm/step; tail lifts 17, 0, 1 mm.",
"clips": [
{
"f": "tw_kn80_k03.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "kn80_k1",
"what": "Stride 80 mm, lift margin 12 mm, knee pull 1 + no-knock-knee limit, 20 s.",
"res": "no fall, 22 s; 7 steps; 148 mm forward (6.8 mm/s); 4/7 lifts >= 8 mm; drift -30 mm; yaw +0.5 deg; stance slip 14.2 mm/step; tail lifts 17, 0, 1 mm.",
"clips": [
{
"f": "tw_kn80_k1.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "kn80_k1_h50",
"what": "Stride 80 mm, lift margin 12 mm, knee pull 1 + no-knock-knee limit, 20 s.",
"res": "no fall, 24 s; 7 steps; 106 mm forward (4.5 mm/s); 1/7 lifts >= 8 mm; drift +27 mm; yaw +0.2 deg; stance slip 18.5 mm/step; tail lifts 0, 0, 3 mm.",
"clips": [
{
"f": "tw_kn80_k1_h50.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Knee direction, stride 90",
"when": "2026-12-12 14:07",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "V",
"name": "kn_base",
"what": "Stride 90 mm, lift margin 12 mm, no knee pull, 20 s.",
"res": "no fall, 21 s; 7 steps; 97 mm forward (4.6 mm/s); 5/7 lifts >= 8 mm; drift +15 mm; yaw +0.2 deg; stance slip 33.9 mm/step; tail lifts 17, 1 mm.",
"clips": [
{
"f": "tw_kn_base.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "kn_h50",
"what": "Stride 90 mm, lift margin 12 mm, planted feet hold their yaw (50), no knee pull, 20 s.",
"res": "no fall, 22 s; 7 steps; 129 mm forward (5.8 mm/s); 3/7 lifts >= 8 mm; drift +19 mm; yaw -5.2 deg; stance slip 21.2 mm/step; tail lifts 0, 0, 1 mm.",
"clips": [
{
"f": "tw_kn_h50.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "kn_k03",
"what": "Stride 90 mm, lift margin 12 mm, knee pull 0.3 + no-knock-knee limit, 20 s.",
"res": "no fall, 21 s; 7 steps; 107 mm forward (5.1 mm/s); 4/7 lifts >= 8 mm; drift +31 mm; yaw +0.4 deg; stance slip 33.7 mm/step; tail lifts 17, 1 mm.",
"clips": [
{
"f": "tw_kn_k03.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "kn_k1",
"what": "Stride 90 mm, lift margin 12 mm, knee pull 1 + no-knock-knee limit, 20 s.",
"res": "no fall, 22 s; 7 steps; 156 mm forward (7.2 mm/s); 5/7 lifts >= 8 mm; drift -28 mm; yaw -1.0 deg; stance slip 16.4 mm/step; tail lifts 17, 0, 0 mm.",
"clips": [
{
"f": "tw_kn_k1.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "kn_k1_h50",
"what": "Stride 90 mm, lift margin 12 mm, knee pull 1 + no-knock-knee limit, 20 s.",
"res": "fell after 24 s; 7 steps; -36 mm forward (-1.5 mm/s); 3/7 lifts >= 8 mm; drift +61 mm; yaw +68.4 deg; stance slip 46.3 mm/step; tail lifts 0, 0, 71 mm.",
"clips": [
{
"f": "tw_kn_k1_h50.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Swing foot turned to the step",
"when": "2026-12-12 13:35",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "V",
"name": "top_w0",
"what": "Stride 90 mm, lift margin 12 mm, free foot yaw (reference), 4 steps, top view.",
"res": "no fall, 13 s; 4 steps; 77 mm forward (5.9 mm/s); 3/4 lifts >= 8 mm; drift -12 mm; yaw -1.7 deg; stance slip 15.1 mm/step; tail lifts 17, 1 mm.",
"clips": [
{
"f": "tw_top_w0.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "top_w50",
"what": "Stride 90 mm, lift margin 12 mm, foot-yaw weight 50: swing foot turns to the step, tail backward, planted feet hold yaw, 4 steps, top view.",
"res": "no fall, 13 s; 4 steps; 83 mm forward (6.4 mm/s); 2/4 lifts >= 8 mm; drift +37 mm; yaw +1.0 deg; stance slip 10.2 mm/step; tail lifts 0, 13 mm.",
"clips": [
{
"f": "tw_top_w50.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "yaw_w0",
"what": "Stride 90 mm, lift margin 12 mm, free foot yaw (reference), 20 s.",
"res": "no fall, 21 s; 7 steps; 97 mm forward (4.6 mm/s); 5/7 lifts >= 8 mm; drift +15 mm; yaw +0.2 deg; stance slip 33.9 mm/step; tail lifts 17, 1 mm.",
"clips": [
{
"f": "tw_yaw_w0.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "yaw_w1",
"what": "Stride 90 mm, lift margin 12 mm, foot-yaw weight 1: swing foot turns to the step, tail backward, planted feet hold yaw, 20 s.",
"res": "no fall, 23 s; 7 steps; 160 mm forward (6.9 mm/s); 1/7 lifts >= 8 mm; drift +26 mm; yaw -2.3 deg; stance slip 9.2 mm/step; tail lifts 0, 0, 1 mm.",
"clips": [
{
"f": "tw_yaw_w1.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "yaw_w10",
"what": "Stride 90 mm, lift margin 12 mm, foot-yaw weight 10: swing foot turns to the step, tail backward, planted feet hold yaw, 20 s.",
"res": "no fall, 22 s; 7 steps; 153 mm forward (7.1 mm/s); 3/7 lifts >= 8 mm; drift +23 mm; yaw +1.7 deg; stance slip 10.6 mm/step; tail lifts 0, 0, 0 mm.",
"clips": [
{
"f": "tw_yaw_w10.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "yaw_w50",
"what": "Stride 90 mm, lift margin 12 mm, foot-yaw weight 50: swing foot turns to the step, tail backward, planted feet hold yaw, 20 s.",
"res": "no fall, 22 s; 7 steps; 162 mm forward (7.5 mm/s); 4/7 lifts >= 8 mm; drift +0 mm; yaw -7.3 deg; stance slip 10.3 mm/step; tail lifts 0, 13, 0 mm.",
"clips": [
{
"f": "tw_yaw_w50.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Speed sweep, friction 1.3",
"when": "2026-12-12 13:14",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "X",
"name": "r13_x1.5_lm10",
"what": "Stride 90 mm, friction 1.3, every motion 1.5x faster, lift once the CoM is 10 mm inside, 60 s.",
"res": "fell after 55 s; 27 steps; 605 mm forward (11.1 mm/s); 21/27 lifts >= 8 mm; drift +122 mm; yaw -29.5 deg; stance slip 32.6 mm/step; tail lifts 4, 1, 1, 1, 26, 14, 12, 23 mm.",
"clips": [
{
"f": "tw_r13_x1.5_lm10.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "r13_x1.5_lm12",
"what": "Stride 90 mm, friction 1.3, every motion 1.5x faster, lift once the CoM is 12 mm inside, 60 s.",
"res": "fell after 28 s; 13 steps; 166 mm forward (5.9 mm/s); 10/13 lifts >= 8 mm; drift +51 mm; yaw -152.6 deg; stance slip 40.9 mm/step; tail lifts 2, 1, 12, 23 mm.",
"clips": [
{
"f": "tw_r13_x1.5_lm12.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "r13_x2_lm10",
"what": "Stride 90 mm, friction 1.3, every motion 2x faster, lift once the CoM is 10 mm inside, 60 s.",
"res": "fell after 29 s; 18 steps; 478 mm forward (16.3 mm/s); 14/18 lifts >= 8 mm; drift -80 mm; yaw -38.7 deg; stance slip 39.8 mm/step; tail lifts 2, 4, 7, 19, 16, 141 mm.",
"clips": [
{
"f": "tw_r13_x2_lm10.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "r13_x2_lm12",
"what": "Stride 90 mm, friction 1.3, every motion 2x faster, lift once the CoM is 12 mm inside, 60 s.",
"res": "fell after 35 s; 22 steps; 655 mm forward (18.7 mm/s); 16/22 lifts >= 8 mm; drift +120 mm; yaw -111.5 deg; stance slip 41.1 mm/step; tail lifts 1, 3, 6, 8, 6, 22, 2 mm.",
"clips": [
{
"f": "tw_r13_x2_lm12.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "r13_x3_lm10",
"what": "Stride 90 mm, friction 1.3, every motion 3x faster, lift once the CoM is 10 mm inside, 60 s.",
"res": "fell after 10 s; 9 steps; 126 mm forward (12.6 mm/s); 8/9 lifts >= 8 mm; drift -104 mm; yaw -1.5 deg; stance slip 27.7 mm/step; tail lifts 5, 11, 15 mm.",
"clips": [
{
"f": "tw_r13_x3_lm10.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "r13_x3_lm12",
"what": "Stride 90 mm, friction 1.3, every motion 3x faster, lift once the CoM is 12 mm inside, 60 s.",
"res": "fell after 8 s; 7 steps; 90 mm forward (11.3 mm/s); 5/7 lifts >= 8 mm; drift +5 mm; yaw -80.3 deg; stance slip 45.9 mm/step; tail lifts 3, 8, 20 mm.",
"clips": [
{
"f": "tw_r13_x3_lm12.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "r13_x4_lm10",
"what": "Stride 90 mm, friction 1.3, every motion 4x faster, lift once the CoM is 10 mm inside, 60 s.",
"res": "fell after 8 s; 9 steps; -127 mm forward (-15.1 mm/s); 7/9 lifts >= 8 mm; drift -10 mm; yaw -142.6 deg; stance slip 52.4 mm/step; tail lifts 6, 5, 46 mm.",
"clips": [
{
"f": "tw_r13_x4_lm10.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "r13_x4_lm12",
"what": "Stride 90 mm, friction 1.3, every motion 4x faster, lift once the CoM is 12 mm inside, 60 s.",
"res": "fell after 8 s; 9 steps; -57 mm forward (-7.3 mm/s); 7/9 lifts >= 8 mm; drift -2 mm; yaw -105.8 deg; stance slip 50.4 mm/step; tail lifts 5, 4, 25 mm.",
"clips": [
{
"f": "tw_r13_x4_lm12.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Speed sweep, friction 2.0",
"when": "2026-12-12 12:58",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "X",
"name": "fast_x1.5_lm10",
"what": "Stride 90 mm, friction 2.0 (torsion 0.05), every motion 1.5x faster, lift once the CoM is 10 mm inside, 60 s.",
"res": "fell after 18 s; 8 steps; 138 mm forward (7.6 mm/s); 5/8 lifts >= 8 mm; drift +88 mm; yaw -0.4 deg; stance slip 18.0 mm/step; tail lifts 2, 1, 15 mm.",
"clips": [
{
"f": "tw_fast_x1.5_lm10.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "fast_x1.5_lm12",
"what": "Stride 90 mm, friction 2.0 (torsion 0.05), every motion 1.5x faster, lift once the CoM is 12 mm inside, 60 s.",
"res": "fell after 18 s; 8 steps; 171 mm forward (9.6 mm/s); 6/8 lifts >= 8 mm; drift +96 mm; yaw -0.5 deg; stance slip 18.2 mm/step; tail lifts 1, 1, 20 mm.",
"clips": [
{
"f": "tw_fast_x1.5_lm12.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "fast_x1_lm10",
"what": "Stride 90 mm, friction 2.0 (torsion 0.05), every motion 1x faster, lift once the CoM is 10 mm inside, 60 s.",
"res": "no fall, 63 s; 20 steps; 504 mm forward (8.0 mm/s); 10/20 lifts >= 8 mm; drift +22 mm; yaw -12.8 deg; stance slip 25.6 mm/step; tail lifts 10, 1, 0, 0, 22, 1 mm.",
"clips": [
{
"f": "tw_fast_x1_lm10.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "fast_x1_lm12",
"what": "Stride 90 mm, friction 2.0 (torsion 0.05), every motion 1x faster, lift once the CoM is 12 mm inside, 60 s.",
"res": "fell after 47 s; 15 steps; 128 mm forward (2.7 mm/s); 9/15 lifts >= 8 mm; drift +167 mm; yaw -75.8 deg; stance slip 45.4 mm/step; tail lifts 10, 1, 0, 0, 97 mm.",
"clips": [
{
"f": "tw_fast_x1_lm12.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "fast_x2_lm10",
"what": "Stride 90 mm, friction 2.0 (torsion 0.05), every motion 2x faster, lift once the CoM is 10 mm inside, 60 s.",
"res": "fell after 19 s; 10 steps; 199 mm forward (10.6 mm/s); 7/10 lifts >= 8 mm; drift +23 mm; yaw -130.2 deg; stance slip 39.8 mm/step; tail lifts 3, 3, 12, 128 mm.",
"clips": [
{
"f": "tw_fast_x2_lm10.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "fast_x2_lm12",
"what": "Stride 90 mm, friction 2.0 (torsion 0.05), every motion 2x faster, lift once the CoM is 12 mm inside, 60 s.",
"res": "fell after 11 s; 6 steps; -19 mm forward (-1.8 mm/s); 2/6 lifts >= 8 mm; drift +174 mm; yaw -42.3 deg; stance slip 28.6 mm/step; tail lifts 5, 3 mm.",
"clips": [
{
"f": "tw_fast_x2_lm12.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "fast_x3_lm10",
"what": "Stride 90 mm, friction 2.0 (torsion 0.05), every motion 3x faster, lift once the CoM is 10 mm inside, 60 s.",
"res": "fell after 13 s; 11 steps; 55 mm forward (4.3 mm/s); 8/11 lifts >= 8 mm; drift +4 mm; yaw -29.5 deg; stance slip 70.6 mm/step; tail lifts 5, 1, 1 mm.",
"clips": [
{
"f": "tw_fast_x3_lm10.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "fast_x3_lm12",
"what": "Stride 90 mm, friction 2.0 (torsion 0.05), every motion 3x faster, lift once the CoM is 12 mm inside, 60 s.",
"res": "fell after 13 s; 12 steps; 14 mm forward (1.1 mm/s); 9/12 lifts >= 8 mm; drift -9 mm; yaw -165.8 deg; stance slip 45.4 mm/step; tail lifts 5, 1, 12, 15 mm.",
"clips": [
{
"f": "tw_fast_x3_lm12.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "fast_x4_lm10",
"what": "Stride 90 mm, friction 2.0 (torsion 0.05), every motion 4x faster, lift once the CoM is 10 mm inside, 60 s.",
"res": "fell after 5 s; 6 steps; 116 mm forward (21.3 mm/s); 4/6 lifts >= 8 mm; drift -139 mm; yaw -2.5 deg; stance slip 53.0 mm/step; tail lifts 7, 22 mm.",
"clips": [
{
"f": "tw_fast_x4_lm10.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "fast_x4_lm12",
"what": "Stride 90 mm, friction 2.0 (torsion 0.05), every motion 4x faster, lift once the CoM is 12 mm inside, 60 s.",
"res": "fell after 7 s; 8 steps; 190 mm forward (25.9 mm/s); 6/8 lifts >= 8 mm; drift +44 mm; yaw +104.8 deg; stance slip 44.8 mm/step; tail lifts 7, 12, 18 mm.",
"clips": [
{
"f": "tw_fast_x4_lm12.mp4",
"cap": ""
}
]
}
]
},
{
"title": "IK weight on planted feet",
"when": "2026-12-12 12:24",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "V",
"name": "sw300k_20",
"what": "IK weight on planted feet x100, 20 s.",
"res": "no fall, 22 s; 8 steps; 151 mm forward (6.9 mm/s); 7/8 lifts >= 8 mm; drift +0 mm; yaw -2.0 deg; stance slip 16.6 mm/step; tail lifts 17, 21, 7 mm.",
"clips": [
{
"f": "tw_sw300k_20.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "sw300k_60",
"what": "IK weight on planted feet x100, 60 s.",
"res": "fell after 43 s; 15 steps; 298 mm forward (6.9 mm/s); 12/15 lifts >= 8 mm; drift -123 mm; yaw +21.9 deg; stance slip 25.3 mm/step; tail lifts 17, 21, 7, 1, 1 mm.",
"clips": [
{
"f": "tw_sw300k_60.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "sw300k_g_60",
"what": "IK weight x100, friction 2.0, elliptic cone, 60 s.",
"res": "fell after 23 s; 8 steps; 75 mm forward (3.3 mm/s); 7/8 lifts >= 8 mm; drift -141 mm; yaw +24.1 deg; stance slip 39.3 mm/step; tail lifts 18, 15 mm.",
"clips": [
{
"f": "tw_sw300k_g_60.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "sw30k_20",
"what": "IK weight on planted feet x10 (30000), 20 s.",
"res": "no fall, 21 s; 7 steps; 144 mm forward (6.9 mm/s); 5/7 lifts >= 8 mm; drift -27 mm; yaw +16.0 deg; stance slip 19.1 mm/step; tail lifts 17, 0, 1 mm.",
"clips": [
{
"f": "tw_sw30k_20.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Lift margin sweep, stride 90",
"when": "2026-12-12 12:14",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "X",
"name": "lm-5_s90",
"what": "Stride 90 mm, lift only once the real CoM is -5 mm inside the two stance feet, 60 s.",
"res": "no fall, 62 s; 20 steps; 525 mm forward (8.5 mm/s); 7/20 lifts >= 8 mm; drift -24 mm; yaw +4.8 deg; tail lifts 0, 1, 2, 1, 5, 5, 1 mm.",
"clips": [
{
"f": "tw_lm-5_s90.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "lm0_s90",
"what": "Stride 90 mm, lift only once the real CoM is 0 mm inside the two stance feet, 60 s.",
"res": "fell after 61 s; 17 steps; 383 mm forward (6.3 mm/s); 7/17 lifts >= 8 mm; drift +131 mm; yaw -19.3 deg; tail lifts 4, 1, 0, 1, 1, 19 mm.",
"clips": [
{
"f": "tw_lm0_s90.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "lm10_s90",
"what": "Stride 90 mm, lift only once the real CoM is 10 mm inside the two stance feet, 60 s.",
"res": "no fall, 62 s; 20 steps; 531 mm forward (8.6 mm/s); 13/20 lifts >= 8 mm; drift +20 mm; yaw +6.5 deg; tail lifts 18, 1, 12, 1, 1, 1, 0 mm.",
"clips": [
{
"f": "tw_lm10_s90.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "lm12_s90",
"what": "Stride 90 mm, lift only once the real CoM is 12 mm inside the two stance feet, 60 s.",
"res": "no fall, 62 s; 21 steps; 536 mm forward (8.6 mm/s); 16/21 lifts >= 8 mm; drift -12 mm; yaw +5.0 deg; tail lifts 17, 1, 17, 1, 18, 1 mm.",
"clips": [
{
"f": "tw_lm12_s90.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "lm12g2e_s90",
"what": "Stride 90 mm, lift margin 12 mm, friction 2.0, torsion 0.05, elliptic cone, 60 s.",
"res": "fell after 58 s; 19 steps; 590 mm forward (10.2 mm/s); 13/19 lifts >= 8 mm; drift +10 mm; yaw +175.9 deg; tail lifts 19, 1, 4, 6, 1, 33 mm.",
"clips": [
{
"f": "tw_lm12g2e_s90.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "lm14_s90",
"what": "Stride 90 mm, lift only once the real CoM is 14 mm inside the two stance feet, 60 s.",
"res": "fell after 46 s; 15 steps; 213 mm forward (4.6 mm/s); 10/15 lifts >= 8 mm; drift +104 mm; yaw -107.7 deg; tail lifts 18, 0, 1, 3 mm.",
"clips": [
{
"f": "tw_lm14_s90.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "lm16_s90",
"what": "Stride 90 mm, lift only once the real CoM is 16 mm inside the two stance feet, 60 s.",
"res": "fell after 16 s; 5 steps; 274 mm forward (17.1 mm/s); 4/5 lifts >= 8 mm; drift -188 mm; yaw -168.6 deg; tail lifts 17, 0 mm.",
"clips": [
{
"f": "tw_lm16_s90.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "lm4_s90",
"what": "Stride 90 mm, lift only once the real CoM is 4 mm inside the two stance feet, 60 s.",
"res": "no fall, 62 s; 17 steps; 415 mm forward (6.7 mm/s); 8/17 lifts >= 8 mm; drift +13 mm; yaw -0.7 deg; tail lifts 2, 1, 0, 1, 1, 15 mm.",
"clips": [
{
"f": "tw_lm4_s90.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Measuring stance slip",
"when": "2026-12-12 12:11",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "V",
"name": "slip_lm12",
"what": "Stride 90 mm, lift margin 12 mm, stance slip measured, 20 s.",
"res": "no fall, 21 s; 7 steps; 97 mm forward (4.6 mm/s); 5/7 lifts >= 8 mm; drift +15 mm; yaw +0.2 deg; stance slip 33.9 mm/step; tail lifts 17, 1 mm.",
"clips": [
{
"f": "tw_slip_lm12.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "slip_lm12g",
"what": "As slip_lm12 with friction 2.0 and an elliptic cone.",
"res": "no fall, 22 s; 7 steps; 164 mm forward (7.5 mm/s); 5/7 lifts >= 8 mm; drift -23 mm; yaw -10.0 deg; stance slip 24.2 mm/step; tail lifts 19, 1, 4 mm.",
"clips": [
{
"f": "tw_slip_lm12g.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "slip_t0",
"what": "As slip_lm12 without ILC replays.",
"res": "no fall, 22 s; 7 steps; 43 mm forward (2.0 mm/s); 2/7 lifts >= 8 mm; drift +2 mm; yaw -4.3 deg; stance slip 28.8 mm/step; tail lifts 10, 1 mm.",
"clips": [
{
"f": "tw_slip_t0.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "slip_t0g",
"what": "No ILC, friction 2.0, elliptic cone, 20 s.",
"res": "no fall, 24 s; 7 steps; 152 mm forward (6.3 mm/s); 1/7 lifts >= 8 mm; drift +6 mm; yaw -0.4 deg; stance slip 26.0 mm/step; tail lifts 0, 2, 5 mm.",
"clips": [
{
"f": "tw_slip_t0g.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "slip_t1",
"what": "As slip_lm12 with one ILC replay.",
"res": "no fall, 22 s; 7 steps; 148 mm forward (6.7 mm/s); 6/7 lifts >= 8 mm; drift -41 mm; yaw +3.8 deg; stance slip 15.8 mm/step; tail lifts 17, 0, 10 mm.",
"clips": [
{
"f": "tw_slip_t1.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Friction 2.0, stride 90",
"when": "2026-12-12 11:29",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "V",
"name": "g2e_s90",
"what": "Stride 90 mm, friction 2.0, torsion 0.05, elliptic friction cone, 60 s.",
"res": "no fall, 60 s; 16 steps; 396 mm forward (6.6 mm/s); 12/16 lifts >= 8 mm; drift -16 mm; yaw -5.9 deg; tail lifts 18, 1, 17, 1, 3 mm.",
"clips": [
{
"f": "tw_g2e_s90.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Shift part of the way before the lift",
"when": "2026-12-12 11:00",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "X",
"name": "pre10_s90",
"what": "Stride 90 mm, shift the body 10 % of the way with three feet down, the rest during the swing, 60 s.",
"res": "fell after 33 s; 17 steps; 293 mm forward (8.9 mm/s); 5/17 lifts >= 8 mm; drift +26 mm; yaw -15.5 deg; tail lifts 0, 0, 2, 1, 23 mm.",
"clips": [
{
"f": "tw_pre10_s90.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "pre20_s90",
"what": "Stride 90 mm, shift the body 20 % of the way with three feet down, the rest during the swing, 60 s.",
"res": "fell after 34 s; 17 steps; 251 mm forward (7.4 mm/s); 4/17 lifts >= 8 mm; drift +4 mm; yaw +33.9 deg; tail lifts 0, 0, 5, 1, 35 mm.",
"clips": [
{
"f": "tw_pre20_s90.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "pre30_s90",
"what": "Stride 90 mm, shift the body 30 % of the way with three feet down, the rest during the swing, 60 s.",
"res": "fell after 22 s; 11 steps; 97 mm forward (4.4 mm/s); 1/11 lifts >= 8 mm; drift +16 mm; yaw +12.6 deg; tail lifts 0, 0, 1, 6 mm.",
"clips": [
{
"f": "tw_pre30_s90.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "pre50_s90",
"what": "Stride 90 mm, shift the body 50 % of the way with three feet down, the rest during the swing, 60 s.",
"res": "fell after 28 s; 13 steps; 202 mm forward (7.2 mm/s); 1/13 lifts >= 8 mm; drift +126 mm; yaw -32.6 deg; tail lifts 0, 1, 0, 3 mm.",
"clips": [
{
"f": "tw_pre50_s90.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "pre70_s90",
"what": "Stride 90 mm, shift the body 70 % of the way with three feet down, the rest during the swing, 60 s.",
"res": "fell after 35 s; 14 steps; 267 mm forward (7.6 mm/s); 4/14 lifts >= 8 mm; drift +29 mm; yaw +42.7 deg; tail lifts 0, 1, 1, 1, 11 mm.",
"clips": [
{
"f": "tw_pre70_s90.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Lift and shift together",
"when": "2026-12-12 10:54",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "X",
"name": "ov_s90",
"what": "Stride 90 mm, lift at once and shift the body during the swing (--overlap), 60 s.",
"res": "fell after 21 s; 13 steps; 86 mm forward (4.1 mm/s); 4/13 lifts >= 8 mm; drift -120 mm; yaw +10.7 deg; tail lifts 0, 0, 1, 12 mm.",
"clips": [
{
"f": "tw_ov_s90.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Stride 90 mm",
"when": "2026-12-12 09:17",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "V",
"name": "s90_m12",
"what": "Stride 90 mm, margin 12 mm, 60 s.",
"res": "no fall, 64 s; 17 steps; 429 mm forward (6.7 mm/s); 9/17 lifts >= 8 mm; drift +22 mm; yaw +2.0 deg; tail lifts 6, 2, 1, 1, 1, 2 mm.",
"clips": [
{
"f": "tw_s90_m12.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "s90_m8",
"what": "Stride 90 mm, margin 8 mm, 60 s.",
"res": "no fall, 63 s; 17 steps; 437 mm forward (6.9 mm/s); 12/17 lifts >= 8 mm; drift +9 mm; yaw +2.1 deg; tail lifts 13, 1, 0, 0, 1, 1 mm.",
"clips": [
{
"f": "tw_s90_m8.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Walk imitation r37",
"when": "2026-12-12 09:14",
"kind": "RL",
"versions": [
{
"v": "X",
"name": "r37",
"what": "V3: as r36 but spawned on the reference start pose, 3000 it.",
"res": "Dragged the main feet early, lifts by 2000; travels less than r36 with a steady 6 cm drift to the right. Last checkpoint: falls 0/16, 8.0 cm forward of 12.4, drift 5.9 cm, joint error 0.036 rad, lifts left 97 / right 95 / tail 99 %.",
"clips": [
{
"f": "r37_model_500_walk.mp4",
"cap": "iteration 500: falls 0/16, 11.1 cm forward of 12.4, drift 1.8 cm, joint error 0.164 rad, lifts left 0 / right 0 / tail 88 %"
},
{
"f": "r37_model_1000_walk.mp4",
"cap": "iteration 1000: falls 0/16, 11.6 cm forward of 12.4, drift 3.7 cm, joint error 0.134 rad, lifts left 0 / right 0 / tail 98 %"
},
{
"f": "r37_model_1500_walk.mp4",
"cap": "iteration 1500: falls 0/16, 11.1 cm forward of 12.4, drift 4.0 cm, joint error 0.118 rad, lifts left 31 / right 0 / tail 97 %"
},
{
"f": "r37_model_2000_walk.mp4",
"cap": "iteration 2000: falls 0/16, 9.7 cm forward of 12.4, drift 5.3 cm, joint error 0.042 rad, lifts left 95 / right 93 / tail 98 %"
},
{
"f": "r37_model_2500_walk.mp4",
"cap": "iteration 2500: falls 0/16, 8.6 cm forward of 12.4, drift 3.5 cm, joint error 0.038 rad, lifts left 97 / right 95 / tail 99 %"
},
{
"f": "r37_model_2999_walk.mp4",
"cap": "iteration 2999: falls 0/16, 8.0 cm forward of 12.4, drift 5.9 cm, joint error 0.036 rad, lifts left 97 / right 95 / tail 99 %"
}
]
}
]
},
{
"title": "Walk imitation r36",
"when": "2026-12-12 06:53",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r36",
"what": "V2: wider position term (std 8 cm), pay when the reference foot is really up, entropy 0.02, random spawn yaw, 3000 it.",
"res": "Walks the reference: every robot 10.6-13.1 cm whatever its spawn yaw. Last checkpoint: falls 0/16, 12.0 cm forward of 12.4, drift 1.2 cm, joint error 0.035 rad, lifts left 98 / right 99 / tail 100 %.",
"clips": [
{
"f": "r36_model_500_walk.mp4",
"cap": "iteration 500: falls 0/16, 2.4 cm forward of 12.4, drift 4.4 cm, joint error 0.153 rad, lifts left 36 / right 13 / tail 86 %"
},
{
"f": "r36_model_1000_walk.mp4",
"cap": "iteration 1000: falls 0/16, -2.2 cm forward of 12.4, drift 9.1 cm, joint error 0.040 rad, lifts left 97 / right 93 / tail 95 %"
},
{
"f": "r36_model_1500_walk.mp4",
"cap": "iteration 1500: falls 0/16, -5.6 cm forward of 12.4, drift 7.5 cm, joint error 0.037 rad, lifts left 97 / right 95 / tail 98 %"
},
{
"f": "r36_model_2000_walk.mp4",
"cap": "iteration 2000: falls 0/16, 1.0 cm forward of 12.4, drift 9.3 cm, joint error 0.035 rad, lifts left 99 / right 98 / tail 99 %"
},
{
"f": "r36_model_2500_walk.mp4",
"cap": "iteration 2500: falls 0/16, 14.2 cm forward of 12.4, drift 1.7 cm, joint error 0.035 rad, lifts left 99 / right 97 / tail 99 %"
},
{
"f": "r36_model_2999_walk.mp4",
"cap": "iteration 2999: falls 0/16, 12.0 cm forward of 12.4, drift 1.2 cm, joint error 0.035 rad, lifts left 98 / right 99 / tail 100 %"
}
]
}
]
},
{
"title": "Walk imitation r35",
"when": "2026-12-12 04:35",
"kind": "RL",
"versions": [
{
"v": "X",
"name": "r35",
"what": "Imitate the 30 s tri_walk reference (joints, trunk, xy, heading, contacts), 3000 it, RTX 3060.",
"res": "Tracks the joints but only the tail lifts; travels about 2 cm. Last checkpoint: falls 0/16, 2.1 cm forward of 12.4, drift 5.4 cm, joint error 0.031 rad, lifts left 32 / right 29 / tail 81 %.",
"clips": [
{
"f": "r35_model_500_walk.mp4",
"cap": "iteration 500: falls 0/16, -0.7 cm forward of 12.4, drift 1.1 cm, joint error 0.240 rad, lifts left 0 / right 0 / tail 0 %"
},
{
"f": "r35_model_1500_walk.mp4",
"cap": "iteration 1500: falls 0/16, -0.9 cm forward of 12.4, drift 7.1 cm, joint error 0.119 rad, lifts left 0 / right 14 / tail 55 %"
},
{
"f": "r35_model_2000_walk.mp4",
"cap": "iteration 2000: falls 0/16, 1.0 cm forward of 12.4, drift 2.5 cm, joint error 0.098 rad, lifts left 4 / right 14 / tail 81 %"
},
{
"f": "r35_model_2500_walk.mp4",
"cap": "iteration 2500: falls 0/16, -0.1 cm forward of 12.4, drift 4.5 cm, joint error 0.043 rad, lifts left 14 / right 27 / tail 82 %"
},
{
"f": "r35_model_2999_walk.mp4",
"cap": "iteration 2999: falls 0/16, 2.1 cm forward of 12.4, drift 5.4 cm, joint error 0.031 rad, lifts left 32 / right 29 / tail 81 %"
}
]
}
]
},
{
"title": "tri_walk tests and the r35 reference",
"when": "2026-12-12 02:41",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "X",
"name": "dbg",
"what": "Debug run: prints the planned and real tail lift, joint residuals, trunk drop.",
"res": "",
"clips": [
{
"f": "tw_dbg.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "exptest",
"what": "Test of --export (walk reference for RL).",
"res": "",
"clips": [
{
"f": "tw_exptest.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "ref30",
"what": "30 s export (tilt 6/10 deg): the reference for RL r35-r37.",
"res": "no fall, 32 s; 9 steps; 134 mm forward (4.2 mm/s); 6/9 lifts >= 8 mm; drift -23 mm; yaw -2.2 deg; tail lifts 4, 0, 0 mm.",
"clips": [
{
"f": "tw_ref30.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "smoke",
"what": "First test of tri_walk.py (rubber soles, timed walk).",
"res": "",
"clips": [
{
"f": "tw_smoke.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Foot outline scale",
"when": "2026-12-12 02:31",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "X",
"name": "o1_s05",
"what": "Foot outlines scaled 0.5 for the margin (compliant ankles).",
"res": "no fall, 33 s; 9 steps; 164 mm forward (5.0 mm/s); 4/9 lifts >= 8 mm; drift +26 mm; yaw -10.4 deg; tail lifts 0, 8, 6 mm.",
"clips": [
{
"f": "tw_o1_s05.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "o2_s03",
"what": "Foot outlines scaled 0.3.",
"res": "no fall, 31 s; 8 steps; 69 mm forward (2.2 mm/s); 5/8 lifts >= 8 mm; drift -7 mm; yaw -6.8 deg; tail lifts 2, 5 mm.",
"clips": [
{
"f": "tw_o2_s03.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "o3_s05_tilt15",
"what": "Foot outlines 0.5, tilt 15 deg.",
"res": "no fall, 31 s; 8 steps; 107 mm forward (3.5 mm/s); 5/8 lifts >= 8 mm; drift -27 mm; yaw -7.3 deg; tail lifts 2, 0, 1 mm.",
"clips": [
{
"f": "tw_o3_s05_tilt15.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Tail margin and lift",
"when": "2026-12-12 02:22",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "X",
"name": "t1_tm15",
"what": "Tail margin 15 mm before the tail lifts.",
"res": "no fall, 32 s; 9 steps; 135 mm forward (4.2 mm/s); 6/9 lifts >= 8 mm; drift +21 mm; yaw +2.1 deg; tail lifts 11, 1, 0 mm.",
"clips": [
{
"f": "tw_t1_tm15.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "t2_tm20",
"what": "Tail margin 20 mm.",
"res": "no fall, 32 s; 10 steps; 193 mm forward (6.0 mm/s); 6/10 lifts >= 8 mm; drift -24 mm; yaw -0.2 deg; tail lifts 3, 0, 1, 0 mm.",
"clips": [
{
"f": "tw_t2_tm20.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "t3_tl30",
"what": "Tail lift 30 mm.",
"res": "no fall, 33 s; 9 steps; 147 mm forward (4.5 mm/s); 5/9 lifts >= 8 mm; drift -33 mm; yaw +0.3 deg; tail lifts 3, 1, 0 mm.",
"clips": [
{
"f": "tw_t3_tl30.mp4",
"cap": ""
}
]
},
{
"v": "X",
"name": "t4_tm15_tilt15",
"what": "Tail margin 15 mm, tail tilt 15 deg.",
"res": "no fall, 31 s; 9 steps; 120 mm forward (3.9 mm/s); 7/9 lifts >= 8 mm; drift -4 mm; yaw -1.6 deg; tail lifts 17, 0, 1 mm.",
"clips": [
{
"f": "tw_t4_tm15_tilt15.mp4",
"cap": ""
}
]
}
]
},
{
"title": "60 s walks, stride 60",
"when": "2026-12-12 01:55",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "V",
"name": "v1_m8",
"what": "Stride 60 mm, margin 8 mm, rubber 1.3, tilt limit 10/15 deg, 60 s.",
"res": "no fall, 62 s; 17 steps; 277 mm forward (4.5 mm/s); 12/17 lifts >= 8 mm; drift +7 mm; yaw -0.1 deg; tail lifts 13, 0, 1, 0, 0, 0 mm.",
"clips": [
{
"f": "tw_v1_m8.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "v2_m12",
"what": "As v1 with margin 12 mm.",
"res": "no fall, 61 s; 16 steps; 281 mm forward (4.6 mm/s); 11/16 lifts >= 8 mm; drift +28 mm; yaw -0.2 deg; tail lifts 6, 0, 0, 0, 0 mm.",
"clips": [
{
"f": "tw_v2_m12.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "v3_m8_s45",
"what": "As v1 with stride 45 mm.",
"res": "no fall, 63 s; 17 steps; 208 mm forward (3.3 mm/s); 12/17 lifts >= 8 mm; drift +16 mm; yaw -0.6 deg; tail lifts 13, 1, 0, 0, 0, 2 mm.",
"clips": [
{
"f": "tw_v3_m8_s45.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "v4_m8_norubber",
"what": "As v1 without rubber soles (friction 0.9).",
"res": "no fall, 61 s; 17 steps; 281 mm forward (4.6 mm/s); 12/17 lifts >= 8 mm; drift +21 mm; yaw +5.6 deg; tail lifts 12, 1, 0, 0, 0, 1 mm.",
"clips": [
{
"f": "tw_v4_m8_norubber.mp4",
"cap": ""
}
]
},
{
"v": "V",
"name": "v5_m8_tilt6",
"what": "As v1 with tilt limit 6/10 deg.",
"res": "no fall, 61 s; 17 steps; 282 mm forward (4.6 mm/s); 11/17 lifts >= 8 mm; drift +5 mm; yaw +2.5 deg; tail lifts 4, 0, 0, 0, 0, 0 mm.",
"clips": [
{
"f": "tw_v5_m8_tilt6.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Checkpoint m8: first closed-loop crawl",
"when": "2026-12-12 01:48",
"kind": "Scripted gait (tri_walk.py)",
"versions": [
{
"v": "V",
"name": "m8_repro",
"what": "The m8 checkpoint rerun on Vast to check it reproduces bit for bit.",
"res": "no fall, None s; 9 steps; 107 mm forward (None mm/s); 7/9 lifts >= 8 mm; drift -1 mm; yaw -0.8 deg; tail lifts 16, 1, 1 mm.",
"clips": [
{
"f": "tw_m8_repro.mp4",
"cap": ""
}
]
}
]
},
{
"title": "Step demos: crawl from primitives",
"when": "2026-12-12 00:06",
"kind": "Scripted",
"versions": [
{
"v": "X",
"name": "open loop",
"what": "Shift, lift, curl, extend, lean played open loop.",
"res": "Open-loop playback; no result was recorded beyond the clip.",
"clips": [
{
"f": "open_loop_step_demo_v1.mp4",
"cap": "step demo v1"
}
]
},
{
"v": "X",
"name": "closed loop, forward",
"what": "Re-planned per step from the simulated state.",
"res": "4/9 real lifts.",
"clips": [
{
"f": "closed_loop_forward_step_demo_cl.mp4",
"cap": "step demo cl"
}
]
},
{
"v": "X",
"name": "nominal",
"what": "Feet back to their nominal places each step.",
"res": "6/9 lifts, about 7.5 cm.",
"clips": [
{
"f": "nominal_step_nominal.mp4",
"cap": "step nominal"
},
{
"f": "nominal_step_nominal_numbered.mp4",
"cap": "step nominal numbered"
}
]
},
{
"v": "V",
"name": "tuck",
"what": "Tuck the foot in, push the trunk, foot back out.",
"res": "9/9 lifts, about 12 cm in 3 cycles, 14 cm sideways drift.",
"clips": [
{
"f": "tuck_step_tuck.mp4",
"cap": "step tuck"
},
{
"f": "tuck_step_tuck_numbered.mp4",
"cap": "step tuck numbered"
}
]
},
{
"v": "X",
"name": "arc v1-v4",
"what": "One continuous arc step per foot, optional inward pull, heading hold, cycle correction.",
"res": "Superseded by the 2D planner; no result was recorded beyond the clips.",
"clips": [
{
"f": "arc_v1_v4_step_arc_v1.mp4",
"cap": "step arc v1"
},
{
"f": "arc_v1_v4_step_arc_v2.mp4",
"cap": "step arc v2"
},
{
"f": "arc_v1_v4_step_arc_v3.mp4",
"cap": "step arc v3"
},
{
"f": "arc_v1_v4_step_arc_v4.mp4",
"cap": "step arc v4"
}
]
},
{
"v": "X",
"name": "unload u1-u2",
"what": "Shift weight off the foot until it carries < 10 % (measured), then step.",
"res": "The load gate never unlocks (13-20 % stays on the foot).",
"clips": [
{
"f": "unload_u1_u2_step_unload_u1.mp4",
"cap": "step unload u1"
},
{
"f": "unload_u1_u2_step_unload_u2.mp4",
"cap": "step unload u2"
}
]
},
{
"v": "X",
"name": "walk w1-w3",
"what": "Shifts never move the trunk back, lean forward when free, tail unload at 20 deg.",
"res": "Superseded by the 2D planner; no result was recorded beyond the clips.",
"clips": [
{
"f": "walk_w1_w3_step_walk_w1.mp4",
"cap": "step walk w1"
},
{
"f": "walk_w1_w3_step_walk_w2.mp4",
"cap": "step walk w2"
},
{
"f": "walk_w1_w3_step_walk_w3.mp4",
"cap": "step walk w3"
}
]
}
]
},
{
"title": "Human crawl reference",
"when": "2026-12-12 00:04",
"kind": "Scripted",
"versions": [
{
"v": "V",
"name": "human skeleton",
"what": "Pose landmarks from a human crawl video.",
"res": "Reference for the leg order.",
"clips": [
{
"f": "human_skeleton_crawl_skeleton.mp4",
"cap": "crawl skeleton"
}
]
}
]
},
{
"title": "Imitation on the five-servo tail (r34)",
"when": "2026-12-11 22:45",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r34",
"what": "Imitate the noyaw key poses, 4000 it.",
"res": "Rear 93-94 %, left outward 86 %, right outward 11 %, inward 0 %; 0 falls.",
"clips": [
{
"f": "r34_r34_model_500.mp4",
"cap": "r34 model 500"
},
{
"f": "r34_r34_model_1000.mp4",
"cap": "r34 model 1000"
},
{
"f": "r34_r34_model_1500.mp4",
"cap": "r34 model 1500"
},
{
"f": "r34_r34_model_2000.mp4",
"cap": "r34 model 2000"
},
{
"f": "r34_r34_model_2500.mp4",
"cap": "r34 model 2500"
},
{
"f": "r34_r34_model_3000.mp4",
"cap": "r34 model 3000"
},
{
"f": "r34_r34_model_3500.mp4",
"cap": "r34 model 3500"
},
{
"f": "r34_r34_model_3999.mp4",
"cap": "r34 model 3999"
}
]
}
]
},
{
"title": "Tuck and high-knee demos",
"when": "2026-12-11 20:43",
"kind": "Scripted",
"versions": [
{
"v": "V",
"name": "tuck",
"what": "Lift one foot and tuck the leg in while it stays up.",
"res": "See the clip; no result was recorded.",
"clips": [
{
"f": "tuck_tuck_left_noyaw.mp4",
"cap": "tuck left noyaw"
}
]
},
{
"v": "V",
"name": "high knee",
"what": "Thigh up, shank vertical on one foot; --hold-height.",
"res": "See the clip; no result was recorded.",
"clips": [
{
"f": "high_knee_knee_up_left_noyaw.mp4",
"cap": "knee up left noyaw"
},
{
"f": "high_knee_knee_up_left_hold_height.mp4",
"cap": "knee up left hold height"
}
]
},
{
"v": "X",
"name": "high knee, locked stance",
"what": "Stance legs locked.",
"res": "Falls.",
"clips": [
{
"f": "high_knee_locked_stance_knee_up_left_locked_stance_falls.mp4",
"cap": "knee up left locked stance FALLS"
}
]
}
]
},
{
"title": "Key poses and the T-bar tail",
"when": "2026-12-11 20:14",
"kind": "Scripted",
"versions": [
{
"v": "X",
"name": "key poses v1",
"what": "Optimised planted-feet key poses played on the servos (sphere tail).",
"res": "Lifting a main foot leaves a sliver of support (CoM margin <= 7 mm).",
"clips": [
{
"f": "key_poses_v1_v1.mp4",
"cap": "v1"
}
]
},
{
"v": "V",
"name": "t_foot lift 3 cm",
"what": "T bar 70 x 12 mm on a yaw servo, passive roll hinge; 3 cm lift.",
"res": "No fall.",
"clips": [
{
"f": "t_foot_lift_3_cm_t_foot_lift0_03.mp4",
"cap": "t foot lift0.03"
}
]
},
{
"v": "X",
"name": "t_foot lift 5 and 7 cm",
"what": "Same with 5 and 7 cm lifts.",
"res": "The CoM leaves the support.",
"clips": [
{
"f": "t_foot_lift_5_and_7_cm_t_foot_lift0_05.mp4",
"cap": "t foot lift0.05"
},
{
"f": "t_foot_lift_5_and_7_cm_t_foot_lift0_07.mp4",
"cap": "t foot lift0.07"
}
]
},
{
"v": "X",
"name": "t_foot replay with ILC",
"what": "Lifted foot must clear the floor; replay with sag compensation.",
"res": "Passive roll hinge tips the robot onto the lifted foot: 0 mm lift.",
"clips": [
{
"f": "t_foot_replay_with_ilc_t_foot_lift3cm_ilc.mp4",
"cap": "t foot lift3cm ilc"
},
{
"f": "t_foot_replay_with_ilc_replay_left_right.mp4",
"cap": "replay left right"
}
]
},
{
"v": "V",
"name": "t_foot_ankle",
"what": "30 g servo on the T bar's roll hinge.",
"res": "Main feet lift 21-30 mm with a 7 cm reach; the rear lift stops (margin 0-6 mm).",
"clips": [
{
"f": "t_foot_ankle_t_foot_ankle_lift0_03.mp4",
"cap": "t foot ankle lift0.03"
},
{
"f": "t_foot_ankle_t_foot_ankle_lift3cm_ilc.mp4",
"cap": "t foot ankle lift3cm ilc"
}
]
},
{
"v": "V",
"name": "t_foot_ankle_light_noyaw",
"what": "Tail with 5 servos: 12 g ankle, no bar yaw servo. The model used from here on.",
"res": "Key poses lift all three feet 18-21 mm.",
"clips": [
{
"f": "t_foot_ankle_light_noyaw_t_foot_ankle_light_noyaw_all_feet.mp4",
"cap": "t foot ankle light noyaw all feet"
}
]
}
]
},
{
"title": "Imitation of the key poses (r33)",
"when": "2026-12-11 18:33",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "r33",
"what": "Follow the 3 cm key poses on the t_foot model, 4000 it.",
"res": "Rear foot up on cue 93-94 %; left / right about 20 % outward, 0 % inward; 0 falls.",
"clips": [
{
"f": "r33_r33_model_500.mp4",
"cap": "r33 model 500"
},
{
"f": "r33_r33_model_1000.mp4",
"cap": "r33 model 1000"
},
{
"f": "r33_r33_model_1500.mp4",
"cap": "r33 model 1500"
},
{
"f": "r33_r33_model_2000.mp4",
"cap": "r33 model 2000"
},
{
"f": "r33_r33_model_2500.mp4",
"cap": "r33 model 2500"
},
{
"f": "r33_r33_model_3000.mp4",
"cap": "r33 model 3000"
},
{
"f": "r33_r33_model_3500.mp4",
"cap": "r33 model 3500"
},
{
"f": "r33_r33_model_3999.mp4",
"cap": "r33 model 3999"
},
{
"f": "r33_r33_model_3999_rear_foot.mp4",
"cap": "r33 model 3999 rear foot"
}
]
}
]
},
{
"title": "Reach: shift the hips, lift and reach one foot (r25-r32)",
"when": "2026-12-11 16:26",
"kind": "RL",
"versions": [
{
"v": "X",
"name": "r25",
"what": "Reach task: per command (foot, direction) shift, lift, hold, reach, land.",
"res": "Never lifted a main foot.",
"clips": [
{
"f": "r25_r25_model_400_reach_tour.mp4",
"cap": "r25 model 400 reach tour"
}
]
},
{
"v": "X",
"name": "r26",
"what": "Tries pay: no early-landing cost, lighter hop cost, entropy 0.025.",
"res": "Never lifted a main foot.",
"clips": [
{
"f": "r26_r26_model_400_reach_tour.mp4",
"cap": "r26 model 400 reach tour"
}
]
},
{
"v": "X",
"name": "r27",
"what": "Reward review: 1 cm lift, hold near the line, linear shift.",
"res": "Never lifted a main foot.",
"clips": [
{
"f": "r27_r27_model_400_reach_tour.mp4",
"cap": "r27 model 400 reach tour"
}
]
},
{
"v": "X",
"name": "r28",
"what": "Fine-tune from r27, hold threshold 7 to 2 cm, shift x3.",
"res": "Stood the CoM on the rear foot.",
"clips": [
{
"f": "r28_r28_model_1300_reach_tour.mp4",
"cap": "r28 model 1300 reach tour"
}
]
},
{
"v": "X",
"name": "r29",
"what": "CoM over the middle half of the stance feet.",
"res": "Drew the main feet together.",
"clips": [
{
"f": "r29_r29_model_1400_reach_tour.mp4",
"cap": "r29 model 1400 reach tour"
}
]
},
{
"v": "X",
"name": "r30",
"what": "Needs a wide tripod.",
"res": "Never lifted a main foot: CoM margin <= 7 mm with the sphere tail tip.",
"clips": [
{
"f": "r30_r30_model_1400_reach_tour.mp4",
"cap": "r30 model 1400 reach tour"
},
{
"f": "r30_r30_model_1600_reach_tour.mp4",
"cap": "r30 model 1600 reach tour"
}
]
},
{
"v": "X",
"name": "r32",
"what": "Reach on the t_foot model (T-bar tail).",
"res": "Main feet still not lifted (the T-bar tail alone was not enough).",
"clips": [
{
"f": "r32_r32_model_500.mp4",
"cap": "r32 model 500"
},
{
"f": "r32_r32_model_1000.mp4",
"cap": "r32 model 1000"
},
{
"f": "r32_r32_model_1500.mp4",
"cap": "r32 model 1500"
},
{
"f": "r32_r32_model_2000.mp4",
"cap": "r32 model 2000"
},
{
"f": "r32_r32_model_2500.mp4",
"cap": "r32 model 2500"
}
]
}
]
},
{
"title": "Real steps and the slow crawl (r14-r24)",
"when": "2026-12-11 12:25",
"kind": "RL",
"versions": [
{
"v": "X",
"name": "r14",
"what": "A step counts only if the foot rises at least 1 cm; every foot once per cycle; flat feet bonus.",
"res": "Even stance, but every foot tapped about 7 times a second with 6 mm strides.",
"clips": [
{
"f": "r14_r14_model_600_tour_level.mp4",
"cap": "r14 model 600 tour level"
}
]
},
{
"v": "X",
"name": "r17",
"what": "r15 (one step per foot per cycle) plus a low-pass action filter, alpha 0.3.",
"res": "Stood still on all feet, no steps.",
"clips": [
{
"f": "r17_r17_model_500_tour_level.mp4",
"cap": "r17 model 500 tour level"
}
]
},
{
"v": "X",
"name": "r19",
"what": "Scuff and extra-step costs 0.5, filter alpha 0.5.",
"res": "Walks about 0.11 m/s pushing with the rear leg; the main feet slide; single-foot flicks under 0.2 s.",
"clips": [
{
"f": "r19_r19_model_1000_tour_level.mp4",
"cap": "r19 model 1000 tour level"
}
]
},
{
"v": "X",
"name": "r20",
"what": "Slow lean crawl: 0.8 Hz clock, half-speed commands, CoM over the stance feet.",
"res": "Stood still: the tracking term paid 53 % for standing.",
"clips": [
{
"f": "r20_r20_model_500_tour_level.mp4",
"cap": "r20 model 500 tour level"
}
]
},
{
"v": "X",
"name": "r22",
"what": "CoM-over-support only during a step (r21 held a foot up).",
"res": "Walks 83-87 % of the command, no falls, slow joints; main feet only pop up for 20-30 ms (bouncing).",
"clips": [
{
"f": "r22_r22_model_400_tour_level.mp4",
"cap": "r22 model 400 tour level"
}
]
},
{
"v": "X",
"name": "r24",
"what": "Balanced step pays the hip shift per real step; micro-hop cost.",
"res": "Walks, but the main feet still slide and pop up for about 30 ms; balanced steps never happened. Walking approach dropped.",
"clips": [
{
"f": "r24_r24_model_400_tour_level.mp4",
"cap": "r24 model 400 tour level"
},
{
"f": "r24_r24_model_600_forward_5s.mp4",
"cap": "r24 model 600 forward 5s"
},
{
"f": "r24_r24_model_600_tour_level.mp4",
"cap": "r24 model 600 tour level"
}
]
}
]
},
{
"title": "Lean: walk while holding a trunk tilt",
"when": "2026-12-11 10:11",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "lean v2 (e02)",
"what": "Commanded tilt up to 30 deg in any direction, loose pose reward 0.2, entropy 0.02.",
"res": "0 falls; lean error 1.1 deg at 15 deg and 2.0 deg at 30 deg; forward and back 80-100 % while leaned; sideways and turning weak.",
"clips": [
{
"f": "lean_v2_e02__model_2700_lean_tour_short.mp4",
"cap": "model 2700 lean tour short"
},
{
"f": "lean_v2_e02__model_3999_lean_tour_full.mp4",
"cap": "model 3999 lean tour full"
}
]
},
{
"v": "V",
"name": "lean v3 (r12, r13)",
"what": "Every foot must step, foot slip costs 20x, yaw-rate error.",
"res": "Heading twist halved (7.6 to 3.8 deg), turn in place L 71 % / R 36 %; the left foot still skated.",
"clips": [
{
"f": "lean_v3_r12_r13__lean_v2_model_3999_tour_level.mp4",
"cap": "lean v2 model 3999 tour level"
},
{
"f": "lean_v3_r12_r13__v3a_model_4400_lean_tour_full.mp4",
"cap": "v3a model 4400 lean tour full"
},
{
"f": "lean_v3_r12_r13__v3b_model_5599_tour_level.mp4",
"cap": "v3b model 5599 tour level"
}
]
}
]
},
{
"title": "Crawl v4-v6",
"when": "2026-12-11 04:26",
"kind": "RL",
"versions": [
{
"v": "V",
"name": "crawl v4",
"what": "1.25 Hz gait clock, one leg up at a time, anti-hop terms, 2000 it on an RTX 5090.",
"res": "Crawls forward, back and stops, about 0 falls; feet only about 3 mm up.",
"clips": [
{
"f": "crawl_v4_v4_model_300.mp4",
"cap": "v4 model 300"
},
{
"f": "crawl_v4_v4_model_600.mp4",
"cap": "v4 model 600"
},
{
"f": "crawl_v4_v4_model_900.mp4",
"cap": "v4 model 900"
},
{
"f": "crawl_v4_v4_model_1800.mp4",
"cap": "v4 model 1800"
},
{
"f": "crawl_v4_v4_model_1999.mp4",
"cap": "v4 model 1999"
}
]
},
{
"v": "V",
"name": "crawl v5",
"what": "Fine-tune from v4: yaw tracking weight 2, swing-height penalty, 16384 envs.",
"res": "Forward 99-102 %, backward 97 %, sideways 75 %, arc 104 %, turn in place left 43 % / right 18 %, no falls; feet about 4 mm.",
"clips": [
{
"f": "crawl_v5_v5_model_2398.mp4",
"cap": "v5 model 2398"
},
{
"f": "crawl_v5_1_forward_0_12.mp4",
"cap": "1 forward 0.12"
},
{
"f": "crawl_v5_2_forward_0_20.mp4",
"cap": "2 forward 0.20"
},
{
"f": "crawl_v5_3_backward_0_08.mp4",
"cap": "3 backward 0.08"
},
{
"f": "crawl_v5_4_sideways_0_05.mp4",
"cap": "4 sideways 0.05"
},
{
"f": "crawl_v5_5_turn_left_0_5.mp4",
"cap": "5 turn left 0.5"
},
{
"f": "crawl_v5_6_turn_right_0_5.mp4",
"cap": "6 turn right 0.5"
},
{
"f": "crawl_v5_7_arc_0_10_and_0_4.mp4",
"cap": "7 arc 0.10 and 0.4"
},
{
"f": "crawl_v5_8_stand.mp4",
"cap": "8 stand"
}
]
},
{
"v": "V",
"name": "crawl v6 from v5",
"what": "Free leg order in the clock, trunk may lean 17 deg free, body smoothness terms.",
"res": "Turn in place left 78 % / right 20 %, smoother body than v5; arcs about 105 %.",
"clips": [
{
"f": "crawl_v6_from_v5_1_forward_0_12.mp4",
"cap": "1 forward 0.12"
},
{
"f": "crawl_v6_from_v5_2_forward_0_20.mp4",
"cap": "2 forward 0.20"
},
{
"f": "crawl_v6_from_v5_3_backward_0_08.mp4",
"cap": "3 backward 0.08"
},
{
"f": "crawl_v6_from_v5_4_sideways_0_05.mp4",
"cap": "4 sideways 0.05"
},
{
"f": "crawl_v6_from_v5_5_turn_left_0_5.mp4",
"cap": "5 turn left 0.5"
},
{
"f": "crawl_v6_from_v5_6_turn_right_0_5.mp4",
"cap": "6 turn right 0.5"
},
{
"f": "crawl_v6_from_v5_7_arc_0_10_and_0_4.mp4",
"cap": "7 arc 0.10 and 0.4"
},
{
"f": "crawl_v6_from_v5_8_stand.mp4",
"cap": "8 stand"
}
]
},
{
"v": "X",
"name": "crawl v6 from v4",
"what": "Same task fine-tuned from v4.",
"res": "Symmetric but weak turning, about 20 % both ways.",
"clips": [
{
"f": "crawl_v6_from_v4_1_forward_0_12.mp4",
"cap": "1 forward 0.12"
},
{
"f": "crawl_v6_from_v4_2_forward_0_20.mp4",
"cap": "2 forward 0.20"
},
{
"f": "crawl_v6_from_v4_3_backward_0_08.mp4",
"cap": "3 backward 0.08"
},
{
"f": "crawl_v6_from_v4_4_sideways_0_05.mp4",
"cap": "4 sideways 0.05"
},
{
"f": "crawl_v6_from_v4_5_turn_left_0_5.mp4",
"cap": "5 turn left 0.5"
},
{
"f": "crawl_v6_from_v4_6_turn_right_0_5.mp4",
"cap": "6 turn right 0.5"
},
{
"f": "crawl_v6_from_v4_7_arc_0_10_and_0_4.mp4",
"cap": "7 arc 0.10 and 0.4"
},
{
"f": "crawl_v6_from_v4_8_stand.mp4",
"cap": "8 stand"
}
]
}
]
},
{
"title": "Crawl v1-v3",
"when": "2026-12-10 23:00",
"kind": "RL",
"versions": [
{
"v": "X",
"name": "crawl v1",
"what": "Velocity crawl, mjlab defaults (8192 envs, 240 it).",
"res": "Learned to stand still: standing scored 57 % of tracking.",
"clips": [
{
"f": "crawl_v1_v1_model_200.mp4",
"cap": "v1 model 200"
}
]
},
{
"v": "X",
"name": "crawl v2",
"what": "Tighter tracking, air-time reward, entropy 0.02.",
"res": "Stepped in place and spun for air-time pay.",
"clips": [
{
"f": "crawl_v2_v2_model_0.mp4",
"cap": "v2 model 0"
},
{
"f": "crawl_v2_v2_model_100.mp4",
"cap": "v2 model 100"
},
{
"f": "crawl_v2_v2_model_300.mp4",
"cap": "v2 model 300"
}
]
},
{
"v": "X",
"name": "crawl v3",
"what": "xy-only tracking, progress term, air time paid once per landing.",
"res": "Tracked 70 % of the command by vibrating its legs at 10-25 Hz.",
"clips": [
{
"f": "crawl_v3_v3_model_200.mp4",
"cap": "v3 model 200"
},
{
"f": "crawl_v3_v3_model_500.mp4",
"cap": "v3 model 500"
}
]
}
]
}
];
window.SUMMARY = [["[3 legs] omni walk", "r86 model_3497", "0 falls in all 8 directions, 31-56 mm/s (mean 47.8), 2.3 deg off course", "Chosen. Open: sideways foot slip (90 deg: 37 % of travel); no turning; flat ground only; re-check on the two-way tail knee model"], ["[2 legs] walk", "r67 model_3896", "top 0.52 m/s, 0 falls; turns, backward and sideways work", "Main two-leg policy. Overshoots slow commands (0.12 -> 0.22 m/s); knee RMS 0.45 N m; stands bow-legged (hip yaw -69 / +37 deg). r95 (cadence) did not fix the overshoot"], ["[2 legs] dash", "r87 model_4695", "top 0.655 m/s, 0 falls", "Speed probe only: heading drifts at low speed, weak backward / left turn, twice the body shake, knee RMS 0.48 N m"], ["[3 -> 2 legs] stand-up", "r97 model_4898", "upright (roll -6, pitch -9 deg), user tail pose within ~20 deg, CoM over the feet; uneven ground 56 % at the hardest row", "Legs touch each other; r92 model_3996 is the uneven-ground best (98 %) but with a curled tail and the CoM behind"], ["[any fall -> 3 legs] recovery", "r91 model_3097", "100 % back up from lying still, airborne 4 %, no jitter; catches falls from two legs too", "Gets up fast (~0.4 s)"], ["[2 -> 3 legs] sit down", "-", "not trained", "Needed by the supervisor (now: fall or reset)"]];
window.SPEED = [{"name": "r64", "pts": [[0.12, 0.204, 0.004], [0.2, 0.258, 0.006], [0.3, 0.322, 0.009], [0.35, 0.345, 0.01], [0.5, 0.37, 0.015], [0.6, 0.357, 0.016], [0.8, 0.304, 0.013]]}, {"name": "r67", "pts": [[0.12, 0.222, 0.008], [0.2, 0.277, 0.009], [0.3, 0.352, 0.009], [0.35, 0.386, 0.009], [0.5, 0.466, 0.013], [0.6, 0.499, 0.016], [0.8, 0.519, 0.022], [1.0, 0.514, 0.023]]}, {"name": "r87", "pts": [[0.12, 0.275, 0.031], [0.2, 0.316, 0.032], [0.3, 0.386, 0.032], [0.35, 0.421, 0.031], [0.5, 0.52, 0.023], [0.6, 0.561, 0.025], [0.8, 0.622, 0.023], [1.0, 0.656, 0.022]]}, {"name": "r95", "pts": [[0.12, 0.244, 0.007], [0.2, 0.298, 0.007], [0.3, 0.374, 0.009], [0.35, 0.409, 0.01], [0.5, 0.476, 0.013], [0.6, 0.493, 0.016], [0.8, 0.498, 0.018], [1.0, 0.482, 0.021]]}];
