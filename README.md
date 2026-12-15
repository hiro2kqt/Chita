# Chita

Chita (from Sanskrit *chitraka*, the root of "cheetah") is the robot's name; the repository,
folders and paths keep the old name `octo`.

Small legged-robot experiments in MuJoCo. Main design: a tripod robot with two
5-DoF legs and a rear leg that doubles as a tail, sized for Feetech HD-1910
servos, a 2S LiPo and 3D-printed PETG parts.

## Layout

| path | what |
|---|---|
| `robots/tripod/` | the tripod model: `spec.py` (all inputs) -> `build.py` -> `validate.py` / `strength.py` -> renders; see its README |
| `robots/tripod/releases/<version>/` | frozen model + short report per version |
| `scripts/` | early shape draft and a gallery renderer |
| `train/` | mjlab training package (tasks for the tripod) |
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

All code and models here are the author's and use primitive shapes only. Earlier
experiments built on the Microduck model by Pollen Robotics (CC-BY-NC-SA-4.0) were
moved out of this repo.

## Changelog

Timeline of every version, run and experiment: [timeline/index.html](timeline/index.html) (open it in a browser).

### Unreleased

- `train/`: mjlab package with the first task, `Mjlab-Crawl-Flat-Tripod` (3-leg
  crawl, velocity commands, flat ground), a CPU smoke-test script and a headless
  video recorder. CPU smoke run (32 envs, 20 iterations) completes; real training
  needs a GPU.
- Microduck-derived scripts, models and renders moved out of the repo.
- `train/kaggle/`: three paste-in cells to train on a free Kaggle T4 (setup,
  train with a compact progress line, export logs zip). Laptop GPU run checked
  (RTX 3050: ~21k env-steps/s at 2048 envs).
- `train/REMOTE.md`: setup on a rented GPU server (RTX 5090 on Vast.ai: ~134k
  env-steps/s at 8192 envs). TensorBoard is now the default logger.
- Crawl task v2 rewards: run vast_v1 (8192 envs, 240 iterations) learned to
  stand still (standing scored ~57% of linear tracking). Tracking std
  0.1/0.5 -> 0.05/0.25, air-time reward on, lighter pose/clearance/action-rate
  terms, entropy 0.02.
- Crawl task v3 rewards: v2 (vast_v2, 350 iterations) stepped in place and spun
  for per-step air-time pay. New `rewards.py`: xy-only and yaw-only tracking
  (no bounce/roll terms), a linear progress-along-command term, air time paid
  once per landing; light roll/pitch-rate penalty.
- Crawl task v4: v3 (vast_v3, 500 iterations) tracked ~70% of the command by
  vibrating its legs at 10-25 Hz. Gait clock (1.25 Hz crawl, one leg up at a
  time, phase in the observations) with a contact-schedule reward; anti-hop
  terms (two or more feet up, body vertical speed); action rate -0.1, joint
  acceleration penalty, entropy back to 0.01.
- vast_v4 (2000 iterations, 8192 envs, ~53 min on an RTX 5090): crawls forward,
  back and stops, no hops, ~0 falls; weak turning (0.48 of 1) and feet lifted
  only ~3 mm. Checkpoint kept in `train/policies/crawl_v4_model_1999.pt`.
- Crawl task v5 + `Mjlab-Crawl-Flat-Tripod-Finetune`: yaw tracking weight 2,
  yaw-progress term, swing-height penalty -1.5; fine-tune task starts at full
  command ranges, no forward-only envs. Resume steps in `train/REMOTE.md`.
- vast_v5 (+400 iterations from v4, 16384 envs): `scripts/eval_policy.py` (16 robots
  per scenario): forward 0.12/0.20 m/s at 99-102%, backward 97% (drifts in yaw),
  sideways 75%, arc 0.10 m/s + 0.4 rad/s at 104%, turn in place left 43% /
  right 18%, no falls. Feet still ~4 mm high. Checkpoint
  `train/policies/crawl_v5_model_2398.pt`. `scripts/progress.sh` log table.
- Crawl task v6 (fine-tune from v5): any leg order within the same 3-slot clock
  (`swing_slots`), trunk may lean up to 17 deg at no cost (`upright_deadband`),
  roll/pitch rate -0.2 and new roll/pitch angular-acceleration penalty, looser
  posture (pose 0.2, walking std 0.5/0.8). `eval_policy.py` reports tilt and
  body jerk.
- vast_v6 runs (64-robot eval): fine-tune from v5 turns in place left 78% / right
  20%, smoother body than v5; fine-tune from v4 is symmetric but weak (~20% both
  ways); training v6 from scratch plateaued with frequent falls. Arcs ~105% in
  all. Checkpoint `train/policies/crawl_v6_model_3197.pt`.
- Lean task `Mjlab-Lean-Flat-Tripod` (`train/src/mjlab_tripod/tasks/lean*.py`): crawl in
  any direction while holding a commanded trunk tilt (projected-gravity target, up to
  30 deg in any direction, ramped 5 -> 30 deg over iterations 300-1500), lean tracking
  instead of the upright term, pose reward off, wider sideways commands. Trained from
  scratch. `scripts/eval_lean.py`: every walk x lean (level, 15, 30 deg in 8 directions)
  in parallel, table + polar plots + video tour. `progress.sh` shows lean columns.
- Lean task v2: lean_v1 (pose reward off, entropy 0.01) stood lopsided, one main leg
  straight under the body like a post; action std 0.13 by iteration 350. Loose pose
  reward back (0.2, std 0.5-0.8 rad), entropy 0.02 for this task (0.03 as a variant).
  `eval_lean.py --tour full`: ~6 min tour with command and measured tilt on each frame.
- Lean v2 result (e02, model_3999): 0 falls; lean error 1.1 deg at 15 deg, 2.0 deg at
  30 deg in every direction. Forward and backward hold 80-100% of the command while
  leaned. Sideways (level 9-48%) and turning in place (24-45%, ~5% at 30 deg) stay weak.
  The 0.03 entropy variant never learned (std 0.9) and was stopped.
  Checkpoint kept as `train/policies/lean_v2_model_3999.pt`.
- Lean v3 fine-tunes (r12, r13): every foot must step (`stance_too_long`), foot slip
  costs 20x more, yaw-rate error penalized. Heading twist walking straight halved
  (7.6 -> 3.8 deg), in-place turning up (L 71%, R 36%); the left foot still skated.
  `eval_lean.py` prints a gait table (per-foot ground time, step rate, slip, twist);
  `--tour level` films every walk with the body level.
- Run naming: every training run is `rNN` (global counter), see `train/RUNS.md`.
- r14 (lean task, from scratch): a step counts only if the foot rose >= 1 cm and
  every foot must make one per gait cycle (`step_cycle`); legs held near the SPIDER
  pose while the lean command is near level (`level_pose`); small bonus for main
  feet flat on the ground (`flat_feet`).
- Since r17: joint targets pass a first-order low-pass filter (`tasks/actions.py`);
  `step_cycle` also charges extra landings of a foot within a cycle.
- `Mjlab-Biped-Flat-Tripod`: walk on the two main legs, rear leg held up as a tail,
  from a two-leg keyframe that stands in sim and survives a side push.
- `Mjlab-Lean-Slow-Flat-Tripod` (r20): 0.8 Hz gait clock, commands about half,
  joint speeds above 3 rad/s cost, and a reward for keeping the CoM over the two
  stance feet while one foot is up (balance by shifting the hips, not by flicks).
  `eval_lean.py --speed-scale 0.5` for it.
- r19-r24 (slow lean crawl variants): the robot either stood still, hovered a foot to
  farm a balance term, or slid its main feet with 20-30 ms bounces; see `train/RUNS.md`.
- `Mjlab-Reach-Flat-Tripod` (r25): no walking. Per command (foot, direction) the robot
  shifts its hips until the CoM is on or just past the line of the other two feet,
  lifts the named foot, holds it, reaches it left / right / out and lands it; the
  farther the landing the more it earns. All three legs trained.
- Reach r25-r32: the robot never lifted a main foot. Static analysis (`scripts/foot_poses.py`):
  with the sphere rear tip, lifting a main foot leaves a sliver of support (CoM margin
  <= 7 mm, less than servo sag). Experiment model `robots/tripod/experiments/t_foot`: rear
  T bar (70 x 12 mm) on an extra yaw servo with a passive roll hinge: margin 14-25 mm
  for every foot. `scripts/reach_keyframes.py` computes planted-feet key poses and plays
  them on the servos (3 cm lift: no fall; 5-7 cm: CoM leaves the support).
- `Mjlab-Imitate-Reach-Flat-Tripod` (r33, t_foot): follow those key poses. Rear foot
  lifts on cue 93-94%; left / right feet ~20% in their outward direction, ~0% inward;
  0 falls. Checkpoint `train/policies/r33_it3999.pt`.
- Key-pose replay fixed: the lifted foot must clear the floor (a free foot hung tilted
  with a corner 3 mm up and never left it). With the lift real, the t_foot passive
  roll hinge lets the robot tip onto the lifted main foot (0 mm lift): the bar acts
  as a point. A servo on that hinge (`experiments/t_foot_ankle`, 30 g) lifts the main
  feet 21-30 mm with a 7 cm reach; the extra tail-end mass stops the rear lift (CoM
  margin ~0-6 mm). `experiments/t_foot_ankle_light` tries a 12 g micro servo.
  `scripts/reach_ilc.py` replays key poses with servo-sag compensation and reports
  real foot heights.
- `experiments/t_foot_ankle_light_noyaw`: tail with 5 servos (12 g ankle on the T bar, no
  bar yaw servo); scripted key poses lift all three feet 18-21 mm. r34 imitates them:
  rear foot 93-94%, left foot outward 86%, right foot outward 11%, inward 0%; 0 falls.
- `scripts/step_demo_cl.py`: slow crawl re-planned per step from the simulated state.
  Modes: forward (4/9 real lifts), nominal (6/9, ~7.5 cm), tuck (tuck the foot in,
  push the trunk, foot back out: 9/9 lifts, ~12 cm in 3 cycles, ~14 cm sideways drift).
  Feet are numbered in the video (1 left, 2 right, 3 tail). `knee_demo.py`, `tuck_demo.py`.
- `scripts/tri_planner.py`: 2D footstep planner, a support triangle that rolls along the
  heading (swing foot = the one farthest from its nominal place around the advanced
  reference body; CoM moved into the two-foot support with a margin before each lift).
  Footstep order 3-1-2 emerges by itself. CoM path / progress: 8x at 30 mm stride,
  3.8x at 60 mm. Continuous mode: shortest CoM path through the safe regions, the foot
  lifts as soon as the CoM is inside (one CoM motion per step, no stops).
- **Checkpoint tri_walk m8** (`scripts/tri_walk_m8.py`, frozen; git tag `ckpt-tri-walk-m8`):
  the continuous plan run closed loop in MuJoCo, 60 mm stride, 8 mm margin. First crawl
  to finish 3 cycles (9 steps) without a fall: 107 mm forward, 1 mm drift, yaw -0.8 deg;
  7/9 lifts 16-20 mm, the tail dragged on 2 steps. Measured foot load is useless as a lift
  gate (13-20 % stays on the foot with the CoM 30 mm inside the support: flat plates and
  stiff servos share load); the gate is the real CoM margin instead.
  `scripts/tri_walk.py` continues from it (rubber soles, timed walks, reach-aware CoM).
- `tri_walk.py` 60 s walks (Vast, rubber soles 1.3, reach-aware CoM, tilt 10/15 deg): no falls
  in 5 variants, 16-17 steps, ~280 mm forward (208 mm at 45 mm stride), drift 5-28 mm;
  main feet lift 14-19 mm every time, but after the first step the tail does not lift
  (0-1 mm, dragged) even with the real CoM 10 mm inside the front-feet support.
  `--export` writes the played poses as a walk reference.
- `Mjlab-Imitate-Walk-Flat-Tripod` (`tasks/walk_imitate.py`, r35): imitate a `tri_walk.py`
  reference (joints, trunk height and tilt, trunk xy and heading, contacts);
  `scripts/eval_walk.py` reports travel, drift, falls and real lifts per foot, and records a
  clip only if a foot really lifted.
- Walk imitation r36 walks: at 2999 all 16 robots travel 10.6-13.1 cm in their own start
  direction (reference 12.4 cm), drift 1.3 cm, 0 falls, feet up on cue 97-100 %.
  Earlier "standing still" means came partly from `eval_walk.py` measuring world x while the
  crawl reset spawns robots at random yaw (+-pi) and +-20 cm; it now measures travel in each
  robot's start frame and lists every robot. `Mjlab-Imitate-Walk-V3-Flat-Tripod` (r37) also
  spawns on the reference start pose, so the position and heading rewards agree with it.

- `tri_walk.py` 90 mm stride sweeps (60 s): lifting before the CoM is inside the stance
  feet fails (`--overlap`, `--pre-shift` 0-70 %: falls, feet cannot leave the floor). The real
  CoM margin before a lift (`--lift-margin`) is the useful knob: 10-12 mm best (531-536 mm,
  no fall), 0 and 14-16 mm fall. Stance feet slide 16-34 mm per step on average; friction
  2.0, an elliptic cone, no ILC or a 100x IK stance weight reduce it only partly.

- `tri_walk.py --knee-w`: a front swing knee is pulled toward the step direction with a
  hard limit against inward (knock-knee) or backward knees; `--hold-stance-yaw` and
  `--foot-yaw-w` made lifts worse and stay off. Best so far: stride 80 mm, `--knee-w 0.3`,
  lift margin 12 mm, `--speed 1.5`: 60 s, 750 mm (12.3 mm/s), no fall, drift 11 mm, no knee
  inward; x2 falls.

- Walk imitation V4 (`Mjlab-Imitate-Walk-V4-Flat-Tripod`, RTX 5090, 0.69 s per iteration at
  4096 envs): the tri_walk stride 80 reference loops one steady three-step cycle so a policy
  walks past the reference; targets in each robot's spawn frame; tail lifts pay double;
  knock-knee penalty; friction 0.8-1.6; the actor sees no base velocity. r38 (x1, 2000 it):
  26.1 cm of 26.0 in 38 s, drift 2.9 cm, every foot lifts 97-100 %, tail included, 0 falls.
  r38b (8192 envs, 1000 it): 30.1 cm. r39 (x1.5): 39.4 cm of 37.3, but every robot drifts
  right 1-22 cm: the looped x1.5 cycle itself travels 11.5 mm sideways per loop (x1: 2.8 mm).
- V5 (`Mjlab-Imitate-Walk-V5-Flat-Tripod`): the looped cycle is straightened (its sideways
  travel removed linearly within the cycle), r40 retrains r39's setup on it.
  `Mjlab-Imitate-Walk-V5-Rough-Tripod`: uneven ground sized to the robot (a third flat,
  bumps up to 8 mm on a 2.5 cm grid, waves up to 1 cm); r41 fine-tunes r39 on it.
- `timeline/`: page of every experiment and version, newest first, with V/X verdicts, what
  changed, measured results and every clip (`python timeline/build.py` regenerates it).

- `tri_walk.py --turn` (degrees per three-step cycle): the 2D planner's SE(2) reference
  (turn by turn/3, then move stride/3), footholds and foot outlines turned with it, the trunk
  heading follows it in the IK (its yaw was clamped to +-34 deg with the tilt bound before).
  Spin in place 30 deg/cycle: 60 s without a fall both ways, +180 deg (reference +190) and
  -192 deg (reference -190), footstep order 3-2-1 / 3-1-2. 60 and 90 deg/cycle fall within
  17-30 s (stance feet slide 56-84 mm per step).

- Left/right bias in the references (`scripts/ref_check.py`): the x1.5 walk had the right foot
  33 mm closer to the trunk than the left, the clockwise spin drifted 50 mm per cycle.
  `scripts/ref_mirror.py` mirrors poses left/right (foot check 0.000 mm): `spin_cwm.json` (the
  counter-clockwise spin mirrored) and `walk_s80_x15sym.json` (a cycle followed by its mirror,
  looped as a 6-step block: 0 mm sideways per loop).
- RL spin in place: r44 (counter-clockwise) turns +134 deg in 40 s (reference +129), r48
  (clockwise, mirrored reference) -134 deg; 0 falls, every foot lifts.
- RL straight walk, drift: every policy turned 20-70 deg over 40 s; narrow exp() heading terms
  go flat once the error is large, and the policy could not see its heading at all. V10 (r54,
  r55) observes the heading error (IMU yaw since the start minus the plan): heading within
  1-2 deg on every robot; r55 walks about 20 mm/s but crabs 11 cm left (r56 adds a squared
  sideways cost). r50 (r39 on the symmetrised reference) and r52 (x1.6, about 17 mm/s) kept.
  `eval_walk.py` now walks the whole episode on looping references (it stopped at the file's
  length), reports trunk turn and tail twist, and can draw paths and a top view.
- Omnidirectional crawl with `tri_walk.py --dir/--legs`: 8 travel directions with the body
  heading fixed (all walk, 178-258 mm in 40 s, trunk within 2 deg), triangle and full-circle
  paths; `--heading-fb` plans each step from the measured heading: a 540 mm-side triangle
  (81 steps, 1.6 m) closes within 17 mm. `--cam-fixed` films the whole path from a still camera.
- Biped, crawl and lean tasks run on the 5-servo tail model (joint patterns include
  `rear_foot_roll`); r57 trains the biped (two legs, tail up) for speed.
- `timeline/` lists every experiment and clip with V/X verdicts (`python timeline/build.py`).
- r56 (V11, squared sideways cost): 0/16, ~19 mm/s, drift 6.2 cm, all feet lift; r59 (r56 on
  uneven ground): 0/16, ~17 mm/s, drift 4.5 cm.
- Omnidirectional RL: `tasks/walk_multi.py` (MultiWalkCommand) loads one looping reference per
  travel direction and picks one per episode; the policy observes the direction. r58 (8
  directions, x1 references): 0/16, 6-10 mm/s, body heading held. tri_walk cannot walk most
  directions at x1.5 (5 of 8 fall), so speed comes from time-scaling the x1 references in RL
  (r60 x1.6, r61 x2.4).
- r60 / r61: omni references time-scaled x1.6 / x2.4 in RL. r61 (checkpoint 1900): 0 falls in
  every direction, about 20 mm/s on average; sideways and backward 25-29 mm/s, forward 16 mm/s
  with a 6 deg rightward bias; the forward diagonals (45, 315) only 5-9 mm/s because one front
  foot barely lifts in that reference. `eval_dirs.sh` (RunPod) evaluates a checkpoint per direction.
- Biped r57 (two legs, tail up, velocity commands): 0 falls, 0.21 m/s forward.
- r62: the omni task looped a bad cycle in some references (45/315: right/left foot lifting 2 mm;
  0: heading -13 deg). A JSON `loop_from_step` now picks the cycle (`scripts/ref_cycles.py` lists
  them). r62 (from r61): 0 falls and >= 90 % lifts in all 8 directions, 16.6-28.7 mm/s (mean
  21.2, r61 18.5 with a 4.8 mm/s direction), mean 3.8 deg off course.
- Biped r63 (r57 fine-tuned with forward commands up to 0.35 m/s): 0.345 m/s forward, 0 falls.
- Timeline page: poster thumbnails for every clip; clips load as they scroll into view.
- Biped speed (r64-r82, [2 legs]): r67 (1.2 Hz gait clock, joint speed penalty above 6 rad/s)
  0.519 m/s; r71 showed the joint speed cap was the limit; lean, free pelvis, crouch, flight and
  averaged-velocity ablations (r78-r82) did not beat r67. r87 (`Mjlab-Biped-Dash-Flat-Tripod`,
  paid for speed) reaches 0.655 m/s but loads the knees above the servo's continuous rating.
- Stand-up [3 -> 2 legs]: r68 (`Standup-V2`) stands on two legs; r83 / r90 (`Standup-V3/V4`) pull
  the tail to a pose and still its flapping foot (r90: 0.1 deg). `scripts/render_side.py` films one
  robot side-on and measures the tail joints.
- Three-leg omni walk [3 legs]: r84 re-picks the 135/225 loop cycles (24 mm/s); r86
  (`Mjlab-Imitate-OmniFree-Flat-Tripod`, along-track position freed, travel paid) is the best:
  0 falls, 48 mm/s mean over 8 directions, 2.3 deg off course. `scripts/foot_slip.py` measures foot
  slip at the touching corners of the box feet.
- Fall recovery [any fall -> 3 legs] (`tasks/recover_env_cfg.py`): r88 from random drops (92 %);
  r89 from a bank of settled lying poses (`scripts/gen_lying_bank.py`), 100 %, no jitter; r91
  forbids jumping (whole body airborne 4 %). `scripts/eval_recover.py` (with `--pre` to fall and
  lie still first) reports recovery per start class, joint speed, hops and jitter.
- Uneven-ground stand-up (r92, `tasks/rough_standup.py`): bumps, steps, slopes and waves built
  from boxes and convex prisms (height fields gave bad box-foot contacts on the GPU) with a
  terrain curriculum; `scripts/eval_standup_rough.py` scores per terrain type and difficulty.
- Two-way tail knee model (`experiments/t_foot_ankle_light_noyaw_tailknee`, rear knee -2.6..2.6
  rad: the HD-1910 is a wide-range bus servo). Stand-up V5/V6 (r93, r94): the tail pose chosen in
  a browser drag tool (`timeline/tail_pose/index.html`), tail may brush the ground, CoM paid for sitting over the soles.
  `scripts/eval_standup_pose.py` reports tail angles, tail load, CoM and a push test.
- `timeline/status.py` writes a live training status page for the GPU pod.
- Stand-up r92 (uneven ground, 98 % at the hardest row), r94 (user tail pose, CoM over the feet) and
  r97 (r94 + upright trunk and leg symmetry on uneven ground); r95 tried a command-following gait
  cadence for the two-leg walk (slow commands still overshoot). `scripts/stance_stats.py` (trunk
  tilt, leg asymmetry), `scripts/eval_standup_pose.py`, `scripts/eval_standup_rough.py --task`.
- `scripts/chita_play.py`: keyboard demo of all skills with an if-else supervisor in plain MuJoCo
  (training servo model, observations checked against the training env); obstacle field with
  stairs; packaged for laptops as a zip (numpy assets, no torch). Keys are read from the physical
  key state, since input methods and key auto-repeat broke key events.
- Timeline: a table of representative models per leg mode and a commanded-vs-measured speed chart
  for the two-leg runs at the top of the page.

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
