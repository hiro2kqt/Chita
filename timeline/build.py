"""Build the timeline's video set and data.js from the shared video folders.

Every source clip is compressed into timeline/v/<name>.mp4 (360 px, full length) and
described in data.js: experiments (newest first), each with versions, each version with
a verdict (V kept / X dropped), what changed and the measured result, and its clips.
Run from anywhere: python timeline/build.py
"""
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "v"
VID = Path("/mnt/ssd1/octo/videos")
BAK = Path("/mnt/ssd1/octo/vast_3060_backup")
BAK5 = Path("/mnt/ssd1/octo/vast_5090_backup")
CKPT = Path("/mnt/ssd1/octo/checkpoints")   # kept runs: <name>/eval
TW = BAK / "tri_walk"           # tri_walk clips and logs from the 3060 machine
TW5 = BAK5 / "tri_walk"         # and from the 5090 machine (turning, directions, paths)
TW_TITLED = VID / "tri_walk/all/titled"
RL = BAK / "rsl_rl/tripod_crawl"

# ---- tri_walk: what each tag changed --------------------------------------------------
def tw_params(tag: str) -> str:
  m = re.match(r"(fast|r13)_x([\d.]+)_lm(\d+)", tag)
  if m:
    mu = "2.0 (torsion 0.05)" if m[1] == "fast" else "1.3"
    return f"Stride 90 mm, friction {mu}, every motion {m[2]}x faster, lift once the CoM is {m[3]} mm inside, 60 s."
  m = re.match(r"k03s80_x([\d.]+)", tag)
  if m:
    return f"Stride 80 mm, knee pull 0.3 with the no-knock-knee limit, lift margin 12 mm, friction 1.3, speed {m[1]}x, 60 s."
  m = re.match(r"kn(80)?_(base|k03|k1|k1_h50|h50)", tag)
  if m:
    s = {"base": "no knee pull", "k03": "knee pull 0.3 + no-knock-knee limit", "k1": "knee pull 1 + no-knock-knee limit",
         "k1_h50": "knee pull 1 + limit, planted feet hold their yaw (50)", "h50": "planted feet hold their yaw (50), no knee pull"}[m[2]]
    return f"Stride {80 if m[1] else 90} mm, lift margin 12 mm, {s}, 20 s."
  m = re.match(r"(yaw|top)_w(\d+)", tag)
  if m:
    w = "free foot yaw (reference)" if m[2] == "0" else f"foot-yaw weight {m[2]}: swing foot turns to the step, tail backward, planted feet hold yaw"
    return f"Stride 90 mm, lift margin 12 mm, {w}, " + ("4 steps, top view." if m[1] == "top" else "20 s.")
  m = re.match(r"lm(-?\d+)_s90", tag)
  if m:
    return f"Stride 90 mm, lift only once the real CoM is {m[1]} mm inside the two stance feet, 60 s."
  m = re.match(r"pre(\d+)_s90", tag)
  if m:
    return f"Stride 90 mm, shift the body {m[1]} % of the way with three feet down, the rest during the swing, 60 s."
  m = re.match(r"dir(\d+)", tag)
  if m:
    return f"Stride 60 mm, travel direction {m[1]} deg from the body heading (body does not turn), lift margin 12 mm, knee pull 0.3, 40 s."
  m = re.match(r"spin(_cw)?(\d+)(_x15)?", tag)
  if m:
    return (f"Spin in place {'clockwise' if m[1] else 'counter-clockwise'}, {m[2]} deg per three-step cycle"
            f"{', every motion 1.5x faster' if m[3] else ''}, lift margin 12 mm, knee pull 0.3, 60 s.")
  fixed = {
    "m8": "Stride 60 mm, margin 8 mm, 9 steps, no rubber: the frozen checkpoint script.",
    "m8_repro": "The m8 checkpoint rerun on Vast to check it reproduces bit for bit.",
    "smoke": "First test of tri_walk.py (rubber soles, timed walk).",
    "exptest": "Test of --export (walk reference for RL).",
    "dbg": "Debug run: prints the planned and real tail lift, joint residuals, trunk drop.",
    "v1_m8": "Stride 60 mm, margin 8 mm, rubber 1.3, tilt limit 10/15 deg, 60 s.",
    "v2_m12": "As v1 with margin 12 mm.",
    "v3_m8_s45": "As v1 with stride 45 mm.",
    "v4_m8_norubber": "As v1 without rubber soles (friction 0.9).",
    "v5_m8_tilt6": "As v1 with tilt limit 6/10 deg.",
    "ref30": "30 s export (tilt 6/10 deg): the reference for RL r35-r37.",
    "t1_tm15": "Tail margin 15 mm before the tail lifts.",
    "t2_tm20": "Tail margin 20 mm.",
    "t3_tl30": "Tail lift 30 mm.",
    "t4_tm15_tilt15": "Tail margin 15 mm, tail tilt 15 deg.",
    "o1_s05": "Foot outlines scaled 0.5 for the margin (compliant ankles).",
    "o2_s03": "Foot outlines scaled 0.3.",
    "o3_s05_tilt15": "Foot outlines 0.5, tilt 15 deg.",
    "s90_m8": "Stride 90 mm, margin 8 mm, 60 s.",
    "s90_m12": "Stride 90 mm, margin 12 mm, 60 s.",
    "ov_s90": "Stride 90 mm, lift at once and shift the body during the swing (--overlap), 60 s.",
    "g2e_s90": "Stride 90 mm, friction 2.0, torsion 0.05, elliptic friction cone, 60 s.",
    "lm12g2e_s90": "Stride 90 mm, lift margin 12 mm, friction 2.0, torsion 0.05, elliptic cone, 60 s.",
    "slip_lm12": "Stride 90 mm, lift margin 12 mm, stance slip measured, 20 s.",
    "slip_lm12g": "As slip_lm12 with friction 2.0 and an elliptic cone.",
    "slip_t0": "As slip_lm12 without ILC replays.",
    "slip_t1": "As slip_lm12 with one ILC replay.",
    "slip_t0g": "No ILC, friction 2.0, elliptic cone, 20 s.",
    "sw30k_20": "IK weight on planted feet x10 (30000), 20 s.",
    "sw300k_20": "IK weight on planted feet x100, 20 s.",
    "sw300k_60": "IK weight on planted feet x100, 60 s.",
    "sw300k_g_60": "IK weight x100, friction 2.0, elliptic cone, 60 s.",
    "ref_s80_x1": "Export of the stride 80 mm, knee 0.3, x1 walk: the reference for RL r38.",
    "ref_spin_ccw": "Export of the 30 deg/cycle counter-clockwise spin: the reference for RL r44.",
    "ref_spin_cw": "Export of the 30 deg/cycle clockwise spin: the reference for RL r45.",
    "curve30_s80": "Stride 80 mm while turning 30 deg per cycle (curved walk), 60 s.",
    "tri_left": "Triangle 0 -> 120 -> 240 deg, 9 steps per side (about 180 mm), body heading fixed.",
    "tri_left_top": "Same triangle, top view.",
    "tri_right_top": "Triangle 0 -> 240 -> 120 deg, top view.",
    "tri_still": "Triangle 0 -> 120 -> 240 deg, still high camera with the path drawn.",
    "tri3_still": "Triangle with 540 mm sides (27 steps each), still camera, open-loop heading.",
    "tri3fb_still": "Triangle with 540 mm sides, each step planned from the measured trunk heading (--heading-fb 5), ILC 1 try.",
    "circle": "Full circle: travel direction 0 -> 330 deg in 30 deg steps, 3 steps each, body heading fixed.",
    "circle_top": "Same circle, top view.",
    "circle_still": "Same circle, still high camera.",
  }
  return fixed.get(tag, "")


def tw_file(name: str) -> Path:
  return TW5 / name if (TW5 / name).exists() else TW / name


def tw_result(tag: str):
  log = tw_file(f"{tag}.log")
  if not log.exists():
    return "", False
  txt = log.read_text(errors="replace")
  m = re.search(r"^summary: (.*)$", txt, re.M)
  if not m:
    return "No summary in the log.", False
  s = m[1]
  g = lambda p: (re.search(p, s) or [None, None])[1]
  fell = g(r"fell (\w+)") == "True"
  t, n, lift = g(r"^(\d+) s walked"), g(r"(\d+) steps"), g(r"(\d+) lifted")
  mm, y, yaw = g(r"travelled (-?\d+) mm"), g(r"y ([-+]\d+) mm"), g(r"yaw ([-+][\d.]+) deg")
  slip, sp = g(r"slip mean ([\d.]+)"), g(r"speed (-?[\d.]+) mm/s")
  if sp is None and mm and t:
    sp = f"{int(mm) / max(1, int(t)):.1f}"
  tail = [int(x) for x in re.findall(r"^step +\d+ foot 3:.*?lift (\d+) mm", txt, re.M)]
  parts = [("fell after " if fell else "no fall, ") + f"{t} s", f"{n} steps", f"{mm} mm forward ({sp} mm/s)",
           f"{lift}/{n} lifts >= 8 mm", f"drift {y} mm", f"yaw {yaw} deg"]
  if slip:
    parts.append(f"stance slip {slip} mm/step")
  if tail:
    parts.append("tail lifts " + ", ".join(map(str, tail[:8])) + (" ..." if len(tail) > 8 else "") + " mm")
  ok = (not fell) and int(lift) >= 0.5 * int(n)  # V: no fall and at least half the steps really lifted
  return "; ".join(parts) + ".", ok


TW_EXPS = [  # (prefix regex, title, verdict rule or fixed)
  (r"tri3fb_", "Large triangle, planned from the measured heading"),
  (r"(tri3_still|tri_still|tri_left|tri_right|circle)", "Paths with the body heading fixed (triangle, circle)"),
  (r"dir\d", "Eight travel directions, body heading fixed"),
  (r"(spin|curve|ref_spin)", "Turning: spin in place and curved walks"),
  (r"ref_s80_x1$", "Reference export for RL V4"),
  (r"k03s80_", "Speed sweep, stride 80, knee pull 0.3"),
  (r"kn80_", "Knee direction, stride 80"),
  (r"kn_", "Knee direction, stride 90"),
  (r"(yaw|top)_w", "Swing foot turned to the step"),
  (r"r13_", "Speed sweep, friction 1.3"),
  (r"fast_", "Speed sweep, friction 2.0"),
  (r"sw\d", "IK weight on planted feet"),
  (r"slip_", "Measuring stance slip"),
  (r"lm-?\d+(_s90|g2e)", "Lift margin sweep, stride 90"),
  (r"g2e_", "Friction 2.0, stride 90"),
  (r"pre\d+", "Shift part of the way before the lift"),
  (r"ov_", "Lift and shift together"),
  (r"s90_", "Stride 90 mm"),
  (r"o\d_", "Foot outline scale"),
  (r"t\d_", "Tail margin and lift"),
  (r"(dbg|exptest|smoke|ref30)$", "tri_walk tests and the r35 reference"),
  (r"v\d_", "60 s walks, stride 60"),
  (r"m8", "Checkpoint m8: first closed-loop crawl"),
]
TW_VERDICT_V = {"ref30", "ref_s80_x1", "m8", "m8_repro"}  # kept regardless of the fall rule
TW_VERDICT_X = {"dbg", "exptest", "smoke", "lm-5_s90",  # lm-5: no fall but drags its feet
                "t1_tm15", "t2_tm20", "t3_tl30", "t4_tm15_tilt15",  # the tail still dragged
                "o1_s05", "o2_s03", "o3_s05_tilt15"}  # margin was not the cause

# ---- RL eval tables ------------------------------------------------------------------
def rl_eval_dir(name: str) -> Path:
  if (CKPT / name / "eval").exists():
    return CKPT / name / "eval"
  for base in (BAK5 / "rsl_rl/tripod_crawl", BAK / "rsl_rl/tripod_crawl"):
    hits = sorted(base.glob(f"*_{name}/eval"))
    if hits:
      return hits[-1]
  return VID / f"walk_imitate/{name}"


def rl_md(md: Path) -> str:
  if not md.exists():
    return ""
  t = md.read_text()
  m = re.search(r"^\| (\d+/\d+) \| ([-\d.]+) \(([-\d.]+)\) \| ([-\d.]+) \| ([-\d.]+) \| (\d+)% \| (\d+)% \| (\d+)% \|", t, re.M)
  if not m:
    return ""
  return (f"falls {m[1]}, {m[2]} cm forward of {m[3]}, drift {m[4]} cm, joint error {m[5]} rad, "
          f"lifts left {m[6]} / right {m[7]} / tail {m[8]} %")


def it_of(p: Path) -> int:
  m = re.search(r"model_(\d+)", p.name)
  return int(m[1]) if m else 0


# ---- older work: hand-written versions --------------------------------------------------
OLD = [
  ("Stand-up r97 [3 -> 2 legs]: upright trunk and symmetric legs on uneven ground", "2026-12-15", [
    ("V", "r97", "[3 -> 2 legs] r94 fine-tuned 1500 it on the uneven ground of r92 (Standup-V7-Rough, two-way tail knee model): trunk tilt beyond 5 deg costs, trunk height held (std 2 cm), left-right leg symmetry (hip pitch, knee, ankle).",
     "model_4898. Flat ground: trunk roll -6.1 / pitch -9.3 deg (r94 -19.7 / -26.9), height 17.3 cm (r94 14.7), both knees straight. Tail servos 1..5 = -2, 0, -40, -31, -9 deg (target 0, 0, -19, -34, 0), off the ground. CoM +0.52 cm; backward push 0.3 m/s 0 % fell, 0.4: 25 %; forward 0.3: 56 %. Uneven ground: stood 97 % at row 3, 77 % at row 6, 56 % at the hardest row (r92 98 %). Known issue: the two legs touch each other 99 % of the time (shanks and feet pressed together).",
     sorted(Path("/mnt/ssd1/octo/videos_r97/titled").glob("*.mp4")))]),
  ("Biped r95 [2 legs]: cadence that follows the command", "2026-12-15", [
    ("X", "r95", "[2 legs] r67 fine-tuned 800 it (Biped-Cadence2): gait clock 0.6 Hz at rest rising to 1.4 Hz at 0.6 m/s (phase integrated per step), forward commands to 0.65, knee torque above 0.35 N m costs.",
     "model_4695: 0 falls; top 0.50 m/s (r67 0.52); slow commands still overshoot, slightly more than r67 (0.12 -> 0.24 m/s): it lengthened its steps instead. Knee RMS 0.41-0.43 N m (r67 0.45).",
     sorted(Path("/mnt/ssd1/octo/videos_r95/titled").glob("*.mp4")))]),
  ("Stand-up r92 / r94 [3 -> 2 legs]: uneven ground; tail pose and CoM", "2026-12-15", [
    ("V", "r94", "[3 -> 2 legs] r93 model_2800 fine-tuned 600 it (Standup-V6): an L1 pull of the tail joints to the user's pose (0, 0, -19, -34, 0 deg), wider pose pay.",
     "model_3399: tail 4, -8, -54, -50, 1 deg: centred, knee bent the cheetah way; CoM +0.32 cm; backward pushes up to 0.5 m/s 0 % fell (r90 fell at 0.2). But it stands tilted (trunk roll -19.7, pitch -26.9 deg), crouched 14.7 cm, one knee 62 deg and one straight: it met the CoM target by leaning. r97 fixes that.",
     sorted(Path("/mnt/ssd1/octo/videos_r94/titled").glob("*.mp4"))),
    ("V", "r92", "[3 -> 2 legs] r90 fine-tuned 1500 it on uneven ground (tasks/rough_standup.py): bumps, 2 cm steps, 10 deg slopes, 1 cm waves from boxes and convex prisms (height fields gave bad foot contacts on the GPU), terrain curriculum.",
     "model_3996: stood at the hardest row 98 % (bumps 100, steps 94, slope 97, waves 100); r90 34 %, r83 32 %. Keeps r90's curled tail and its CoM 1.1 cm behind the feet. Clips with CPU physics fell more often than the GPU score: the contacts differ; clips use GPU physics.",
     sorted(Path("/mnt/ssd1/octo/videos_r92/titled").glob("*.mp4")))]),
  ("Keyboard demo: all skills with an if-else supervisor", "2026-12-15", [
    ("V", "chita_play", "train/scripts/chita_play.py (and Y:\\octo\\chita_play.zip): the four skills (r91 recover / stand on three legs, r86 three-leg walk, r92 stand-up, r67 two-leg walk) rebuilt in plain MuJoCo with the training servo model; each skill's observation and action mapping checked against the training env (error < 2e-6). Hold W A S D (or arrows) to move, U to stand up, falls caught automatically; an obstacle field (bumps, blocks, 20 deg slopes, waves, stairs up and down) on keys 1-7.",
     "Runs on a laptop CPU (1.8 ms per control step). Keys are read from the physical key state (X11 / Windows / macOS): an input method (ibus, Telex) and key auto-repeat broke key events. On the obstacle field the flat-trained walks get through bumps, blocks, slopes and waves with stumbles, fall on the way down the stairs and cannot climb them.",
     [])]),
  ("Stand-up stance r90 / r93 [3 -> 2 legs]: still tail, tail pose, CoM over the feet", "2026-12-15", [
    ("X", "r93 stopped", "[3 -> 2 legs] r90 fine-tuned on the two-way tail knee model (experiments/t_foot_ankle_light_noyaw_tailknee): the tail posed by the user in the drag tool (tail_pose/index.html; servos 1..5 = 0, 0, -19, -34, 0 deg) may brush the ground (<= 15 % of the weight), tail joints near a limit cost, CoM paid for sitting over the two soles.",
     "Stopped at model_2800 (300 it). The CoM part worked: CoM +0.27 cm ahead of the soles (r90 -1.12 cm, behind); backward push 0.3 m/s: 0 % fell (r90 100 %). The tail did not move to the target (servo 3 -116 deg, servo 4 +73 deg): the exp(-err/0.15^2) pose pay is ~0 that far away, so it gives no pull. r94 adds an L1 pull.",
     []),
    ("V", "r90", "[3 -> 2 legs] r83 fine-tuned 500 it: after the ramp tail joint speed costs (tail foot roll x4), pose pull tighter.",
     "model_2497: tail foot roll after 3 s 0.1 deg / 0.00 rad/s (r83 11.4 deg / 0.36 rad/s), 0/16 falls. But the tail sits against four joint limits (yaw 95 deg, roll 29, pitch -132, foot roll -46): swung to one side and folded up. CoM 1.12 cm behind the feet; a 0.2 m/s backward push tips it over (forward 0.4 m/s is fine).",
     sorted(Path("/mnt/ssd1/octo/videos_r90/titled").glob("*.mp4")))]),
  ("Fall recovery r89 / r91 [any fall -> 3 legs]: get up from lying still, no jumping", "2026-12-15", [
    ("V", "r91", "[any fall -> 3 legs] r89 fine-tuned 800 it: some part of the robot must touch the ground; each airborne step costs, 3 in a row (60 ms) end the episode.",
     "model_3097, 256 starts from a settled lying pose: 100 % up and held, median 0.44 s. Whole body airborne (>= 2 steps): 4 % (r89 22 %), on its back 9 % (r89 53 %). Jitter 0. Still gets up fast (~0.4 s).",
     sorted(Path("/mnt/ssd1/octo/videos_r91/titled").glob("*.mp4"))),
    ("V", "r89", "[any fall -> 3 legs] r88 fine-tuned 800 it from a bank of 20 000 settled lying poses (gen_lying_bank.py), 8 s episodes; joint speed above 5 rad/s, action rate, jitter once up and hops cost.",
     "model_2298: 100 % up and held (r88 92 % / 66 %), jitter 0.00 rad/s (r88 3.3), peak joint speed median 7.7 rad/s (r88 8.7), median 0.42 s. Whole body airborne 22 % (on its back 53 %).",
     sorted(Path("/mnt/ssd1/octo/videos_r89/titled").glob("*.mp4")))]),
  ("Biped dash r87 [2 legs]: top speed", "2026-12-15", [
    ("V", "r87", "[2 legs] r67 model_3896 fine-tuned 800 it, paid for forward speed (dash).",
     "model_4695: top 0.655 m/s, 0 falls; 5.4 steps/s, 12.1 cm steps, pitch 16 deg, 8 % flight. Hip pitch at 70 % of the servo speed, torque p99 at stall (0.98 N m), knee RMS 0.48-0.49 N m above the 0.35 continuous rating: too hot for a real servo over long runs.",
     sorted(Path("/mnt/ssd1/octo/videos_r87/titled").glob("*.mp4")))]),
  ("Fall recovery r88 [any fall -> 3 legs]: back up from any fall", "2026-12-15", [
    ("V", "r88", "[any fall -> 3 legs] from scratch, 1500 it: dropped from 10-20 cm at a random orientation (on its side, back, nose), joints off by up to 1.5 rad; must return to the SPIDER three-leg stance and hold it. Clip: 8 falls in a row.",
     "model_1499, 256 falls: 92 % back in the stance at the end (on its side 92 %, on its back 96 %), median 0.48 s to get up (on its back 0.68 s); untrained 0 % from side or back. Once up it never tips again, but lifts a foot about 10 % of the time (66 % stay planted >= 90 % of the last second).",
     sorted(Path("/mnt/ssd1/octo/videos_r88/titled").glob("*.mp4")))]),
  ("RL omni r85 / r86 [3 legs]: faster references, travel paid", "2026-12-15", [
    ("V", "r86 best", "[3 legs] r84 fine-tuned 600 it: along-track position freed, travel speed paid, joints looser.",
     "model_3497: the best three-leg walk so far. 0 falls in all 8 directions, 31-56 mm/s (mean 48, r84 24); off course mean 2.3 deg, worst 4.6 (r84 3.9 / 6.8). Servos lighter than r84: RMS <= 0.27 N m, p99 speed <= 37 %, at torque limit <= 2 %. Foot slip at the touching corner 8-37 % of travel (r84 24-69 %); worst in sideways walks (90: right foot 37 %). Joint error vs reference 0.26 rad (r84 0.15): it departs from the keyframe gait.",
     sorted(Path("/mnt/ssd1/octo/videos_r86/titled").glob("*.mp4"))),
    ("X", "r85", "[3 legs] r84 fine-tuned 600 it on references time-scaled x3.2 (was x2.4).",
     "model_3497: 0 falls; 25-44 mm/s (mean 32); off course 225 deg -11.4 (worse). Beaten by r86.",
     sorted(Path("/mnt/ssd1/octo/videos_r85/titled").glob("*.mp4")))]),
  ("Stand-up r83 [3 -> 2 legs]: tail straight back", "2026-12-15", [
    ("V", "r83", "[3 -> 2 legs] r68 fine-tuned 500 it: after the ramp the tail is pulled straight back.",
     "model_1998: stands on two legs, 0 falls. The front view hid the tail: side-on it is folded up behind the trunk and its foot keeps flapping (rear_foot_roll 11.4 deg range, 0.36 rad/s RMS after 3 s; r68 19.5 deg, 0.50). r90 stills it.",
     sorted(Path("/mnt/ssd1/octo/videos_r83/titled").glob("*.mp4")))]),
  ("Biped speed ablations on r67 [2 legs] (r79-r82)", "2026-12-15", [
    ("X", "r79 free pelvis", "[2 legs] as r77 control, plus main hip yaw (pelvis rotation) free.",
     "model_4695: 0 falls; top 0.454 m/s (r77 control 0.470).", sorted(Path("/mnt/ssd1/octo/videos_r79/titled").glob("*.mp4"))),
    ("X", "r80 crouch", "[2 legs] as r77, trunk height free from 13 cm.",
     "model_4695: 0 falls; top 0.447 m/s.", sorted(Path("/mnt/ssd1/octo/videos_r80/titled").glob("*.mp4"))),
    ("X", "r81 flight", "[2 legs] as r77, flight phase allowed.",
     "model_4695: 0 falls; top 0.486 m/s (+3 %), still below r67 0.519.", sorted(Path("/mnt/ssd1/octo/videos_r81/titled").glob("*.mp4"))),
    ("X", "r82 averaged velocity", "[2 legs] as r77, tracks the velocity averaged over 0.5 s (sway and surge allowed).",
     "model_4695: 0 falls; top 0.485 m/s (+3 %), still below r67 0.519.", sorted(Path("/mnt/ssd1/octo/videos_r82/titled").glob("*.mp4")))]),
  ("RL omni r84 [3 legs]: loop start fixed for 135 / 225", "2026-12-14", [
    ("V", "r84", "[3 legs] r62 model_2499 fine-tuned 400 it after re-picking the looped cycle of the 135 and 225 references (loop_from_step 13). One clip per direction, 16 robots, 40 s.",
     "model_2898: 0/16 falls in all 8 directions, 17.6-30.9 mm/s (mean 24.4, r62 21.2). Off course: 45 -4.2 deg (r62 +8.5), 225 -2.5 (r62 -6.7); mean 3.9 deg (r62 3.8): 180 (-6.8) and 90 (+6.2) are now the worst. Diagonals 45/315 follow the reference pose loosely (joint error 0.31 rad, others 0.1).",
     sorted(Path("/mnt/ssd1/octo/videos_r84/titled").glob("*.mp4")))]),
  ("Biped speed ablations on r67 [2 legs] (r77, r78)", "2026-12-15", [
    ("X", "r77 control", "[2 legs] r67 model_3896 fine-tuned 800 it, commands up to 1.0 m/s, nothing else changed: the baseline for r78-r82.",
     "model_4695: 0 falls; top 0.470 m/s at cmd 0.6 (r67 0.519): commands out of reach make it slower. 4.3 steps/s, 10.8 cm steps.",
     sorted(Path("/mnt/ssd1/octo/videos_r77/titled").glob("*.mp4"))),
    ("X", "r78 lean 25", "[2 legs] as r77, plus the trunk may pitch nose-down up to 25 deg without cost.",
     "model_4695: 0 falls; top 0.468 m/s, same as the control. It did not use the freedom: mean pitch 8.4 deg (r77 7.3).",
     sorted(Path("/mnt/ssd1/octo/videos_r78/titled").glob("*.mp4")))]),
  ("Biped speed ablations on r64 [2 legs] (r69-r71)", "2026-12-14", [
    ("X", "r69 control", "[2 legs] r64 model_3097 fine-tuned 800 it, commands up to 1.0 m/s, 0.8 Hz clock, joint speed limit 3 rad/s.",
     "model_3896: 0 falls; top 0.348 m/s at cmd 0.5, then slower (1.0 -> 0.234). Commands alone do not add speed.",
     sorted(Path("/mnt/ssd1/octo/videos_r69/titled").glob("*.mp4"))),
    ("X", "r70 clock 1.6 Hz", "[2 legs] as r69, gait clock 1.6 Hz (each foot; about 3.2 steps/s in all).",
     "model_3896: 0 falls; top 0.330 m/s. It followed the clock at 3.3 steps/s, slower than the 4.1 r64 chose itself; tail foot roll held at its torque limit.",
     sorted(Path("/mnt/ssd1/octo/videos_r70/titled").glob("*.mp4"))),
    ("V", "r71 joint speed 9", "[2 legs] as r69, joint speed penalty only above 9 rad/s (was 3).",
     "model_3896: 0 falls; top 0.497 m/s (r69 0.348): the joint speed cap was a real limit. Hip pitch at 69 % of no-load speed, knee RMS 0.47 N m (continuous rating 0.35).",
     sorted(Path("/mnt/ssd1/octo/videos_r71/titled").glob("*.mp4")))]),
  ("Stand-up r68 [3 -> 2 legs]: from three legs to two", "2026-12-14", [
    ("V", "r68", "[3 -> 2 legs] stand-up V2 from scratch, 1500 it: tail down after the 2 s ramp costs -10, two feet down with the tail up pays +4.",
     "model_1499: stands up on two legs every time, 0 falls, tail off the ground after the ramp. The tail ends swung to one side, not straight back (r83 addresses this).",
     sorted(Path("/mnt/ssd1/octo/videos_r68/titled").glob("*.mp4")))]),
  ("Biped r67 [2 legs]: 1.2 Hz clock, joint speed to 6 rad/s", "2026-12-14", [
    ("V", "r67", "[2 legs] r64 model_3097 fine-tuned 800 it: gait clock 1.2 Hz, joint speed penalty above 6 rad/s, commands to 0.6 m/s.",
     "model_3896: 0 falls; top 0.519 m/s at cmd 0.8 (r64 0.370), the fastest two-leg walk so far. At 0.6: 4.7 steps/s, 10.6 cm steps, no flight, joints at 68 % of no-load speed, knee RMS 0.45 N m. Overshoots slow, backward and sideways commands.",
     sorted(Path("/mnt/ssd1/octo/videos_r67/titled").glob("*.mp4")))]),
  ("Biped r64/r65 [2 legs]: commands to 0.6 / 0.8", "2026-12-13", [
    ("V", "r64", "[2 legs] r63 model_2298 fine-tuned 800 it with forward commands up to 0.6 m/s.",
     "model_3097: 0 falls; top 0.370 m/s at cmd 0.5; faster commands make it slower (0.8 -> 0.304). Servos far from their limits.",
     sorted(Path("/mnt/ssd1/octo/videos_r64/titled").glob("*.mp4"))),
    ("X", "r65", "[2 legs] as r64 with commands up to 0.8 m/s.",
     "model_3097: 0 falls; top 0.336 m/s, worse than r64: too far a target.",
     sorted(Path("/mnt/ssd1/octo/videos_r65/titled").glob("*.mp4")))]),
  ("Biped r63: faster two-leg walk", "2026-12-13", [
    ("V", "r63", "r57 fine-tuned 800 it with forward commands up to 0.35 m/s from the start (r57 never reached its 0.20 stage). Each clip: one command, 16 robots.",
     "0 falls in all 10 scenarios. Forward 0.30 -> 0.304 m/s, 0.35 -> 0.345 m/s; backward and sideways still overshoot (sideways 0.05 -> 0.206).",
     sorted(Path("/mnt/ssd1/octo/videos_r63/titled").glob("*.mp4"), key=lambda p: int(p.stem.split("_")[1])))]),
  ("Biped r57: two legs, tail up", "2026-12-13", [
    ("V", "r57", "Velocity-command biped task on the 5-servo tail model, 1500 it from scratch, RunPod A4500. Each clip: one command, 16 robots.",
     "0 falls in every scenario. Forward command 0.20 m/s -> 0.210 m/s measured (0.12 -> 0.160); backward and sideways overshoot (sideways 0.05 -> 0.265, heading drifts 20 deg); turns 0.68-0.73 rad/s for 0.5.",
     sorted(Path("/mnt/ssd1/octo/videos_r57/titled").glob("*.mp4")))]),
  ("Crawl v1-v3", "2026-12-10", [
    ("X", "crawl v1", "Velocity crawl, mjlab defaults (8192 envs, 240 it).", "Learned to stand still: standing scored 57 % of tracking.", [VID/"v1_model_200.mp4"]),
    ("X", "crawl v2", "Tighter tracking, air-time reward, entropy 0.02.", "Stepped in place and spun for air-time pay.", sorted(VID.glob("v2_model_*.mp4"), key=it_of)),
    ("X", "crawl v3", "xy-only tracking, progress term, air time paid once per landing.", "Tracked 70 % of the command by vibrating its legs at 10-25 Hz.", sorted(VID.glob("v3_model_*.mp4"), key=it_of))]),
  ("Crawl v4-v6", "2026-12-11", [
    ("V", "crawl v4", "1.25 Hz gait clock, one leg up at a time, anti-hop terms, 2000 it on an RTX 5090.", "Crawls forward, back and stops, about 0 falls; feet only about 3 mm up.", sorted(VID.glob("v4_model_*.mp4"), key=it_of)),
    ("V", "crawl v5", "Fine-tune from v4: yaw tracking weight 2, swing-height penalty, 16384 envs.", "Forward 99-102 %, backward 97 %, sideways 75 %, arc 104 %, turn in place left 43 % / right 18 %, no falls; feet about 4 mm.", [VID/"v5_model_2398.mp4"] + sorted((VID/"v5_eval").glob("*.mp4"))),
    ("V", "crawl v6 from v5", "Free leg order in the clock, trunk may lean 17 deg free, body smoothness terms.", "Turn in place left 78 % / right 20 %, smoother body than v5; arcs about 105 %.", sorted((VID/"v6_eval").glob("*.mp4"))),
    ("X", "crawl v6 from v4", "Same task fine-tuned from v4.", "Symmetric but weak turning, about 20 % both ways.", sorted((VID/"v6_from_v4_eval").glob("*.mp4")))]),
  ("Lean: walk while holding a trunk tilt", "2026-12-11", [
    ("V", "lean v2 (e02)", "Commanded tilt up to 30 deg in any direction, loose pose reward 0.2, entropy 0.02.", "0 falls; lean error 1.1 deg at 15 deg and 2.0 deg at 30 deg; forward and back 80-100 % while leaned; sideways and turning weak.", sorted((VID/"lean_v2_e02").glob("*.mp4"))),
    ("V", "lean v3 (r12, r13)", "Every foot must step, foot slip costs 20x, yaw-rate error.", "Heading twist halved (7.6 to 3.8 deg), turn in place L 71 % / R 36 %; the left foot still skated.", sorted((VID/"lean_v3").glob("*.mp4")))]),
  ("Real steps and the slow crawl (r14-r24)", "2026-12-11", [
    ("X", "r14", "A step counts only if the foot rises at least 1 cm; every foot once per cycle; flat feet bonus.", "Even stance, but every foot tapped about 7 times a second with 6 mm strides.", [VID/"r14/r14_model_600_tour_level.mp4"]),
    ("X", "r17", "r15 (one step per foot per cycle) plus a low-pass action filter, alpha 0.3.", "Stood still on all feet, no steps.", [VID/"r17/r17_model_500_tour_level.mp4"]),
    ("X", "r19", "Scuff and extra-step costs 0.5, filter alpha 0.5.", "Walks about 0.11 m/s pushing with the rear leg; the main feet slide; single-foot flicks under 0.2 s.", [VID/"r19/r19_model_1000_tour_level.mp4"]),
    ("X", "r20", "Slow lean crawl: 0.8 Hz clock, half-speed commands, CoM over the stance feet.", "Stood still: the tracking term paid 53 % for standing.", [VID/"r20/r20_model_500_tour_level.mp4"]),
    ("X", "r22", "CoM-over-support only during a step (r21 held a foot up).", "Walks 83-87 % of the command, no falls, slow joints; main feet only pop up for 20-30 ms (bouncing).", [VID/"r22/r22_model_400_tour_level.mp4"]),
    ("X", "r24", "Balanced step pays the hip shift per real step; micro-hop cost.", "Walks, but the main feet still slide and pop up for about 30 ms; balanced steps never happened. Walking approach dropped.", sorted((VID/"r24").glob("*.mp4")))]),
  ("Reach: shift the hips, lift and reach one foot (r25-r32)", "2026-12-11", [
    ("X", "r25", "Reach task: per command (foot, direction) shift, lift, hold, reach, land.", "Never lifted a main foot.", [VID/"r25/r25_model_400_reach_tour.mp4"]),
    ("X", "r26", "Tries pay: no early-landing cost, lighter hop cost, entropy 0.025.", "Never lifted a main foot.", [VID/"r26/r26_model_400_reach_tour.mp4"]),
    ("X", "r27", "Reward review: 1 cm lift, hold near the line, linear shift.", "Never lifted a main foot.", [VID/"r27/r27_model_400_reach_tour.mp4"]),
    ("X", "r28", "Fine-tune from r27, hold threshold 7 to 2 cm, shift x3.", "Stood the CoM on the rear foot.", [VID/"r28/r28_model_1300_reach_tour.mp4"]),
    ("X", "r29", "CoM over the middle half of the stance feet.", "Drew the main feet together.", [VID/"r29/r29_model_1400_reach_tour.mp4"]),
    ("X", "r30", "Needs a wide tripod.", "Never lifted a main foot: CoM margin <= 7 mm with the sphere tail tip.", sorted((VID/"r30").glob("*.mp4"), key=it_of)),
    ("X", "r32", "Reach on the t_foot model (T-bar tail).", "Main feet still not lifted (the T-bar tail alone was not enough).", sorted((VID/"r32").glob("*.mp4"), key=it_of))]),
  ("Key poses and the T-bar tail", "2026-12-11", [
    ("X", "key poses v1", "Optimised planted-feet key poses played on the servos (sphere tail).", "Lifting a main foot leaves a sliver of support (CoM margin <= 7 mm).", [VID/"reach_scripted/v1.mp4"]),
    ("V", "t_foot lift 3 cm", "T bar 70 x 12 mm on a yaw servo, passive roll hinge; 3 cm lift.", "No fall.", [VID/"reach_scripted/t_foot_lift0.03.mp4"]),
    ("X", "t_foot lift 5 and 7 cm", "Same with 5 and 7 cm lifts.", "The CoM leaves the support.", [VID/"reach_scripted/t_foot_lift0.05.mp4", VID/"reach_scripted/t_foot_lift0.07.mp4"]),
    ("X", "t_foot replay with ILC", "Lifted foot must clear the floor; replay with sag compensation.", "Passive roll hinge tips the robot onto the lifted foot: 0 mm lift.", [VID/"reach_scripted/fix/t_foot_lift3cm_ilc.mp4", VID/"reach_scripted/replay_left_right.mp4"]),
    ("V", "t_foot_ankle", "30 g servo on the T bar's roll hinge.", "Main feet lift 21-30 mm with a 7 cm reach; the rear lift stops (margin 0-6 mm).", [VID/"reach_scripted/t_foot_ankle_lift0.03.mp4", VID/"reach_scripted/fix/t_foot_ankle_lift3cm_ilc.mp4"]),
    ("V", "t_foot_ankle_light_noyaw", "Tail with 5 servos: 12 g ankle, no bar yaw servo. The model used from here on.", "Key poses lift all three feet 18-21 mm.", [VID/"reach_scripted/fix/t_foot_ankle_light_noyaw_all_feet.mp4"])]),
  ("Imitation of the key poses (r33)", "2026-12-11", [
    ("V", "r33", "Follow the 3 cm key poses on the t_foot model, 4000 it.", "Rear foot up on cue 93-94 %; left / right about 20 % outward, 0 % inward; 0 falls.", sorted((VID/"r33").glob("*.mp4"), key=it_of))]),
  ("Tuck and high-knee demos", "2026-12-11", [
    ("V", "tuck", "Lift one foot and tuck the leg in while it stays up.", "See the clip; no result was recorded.", [VID/"reach_scripted/fix/tuck_left_noyaw.mp4"]),
    ("V", "high knee", "Thigh up, shank vertical on one foot; --hold-height.", "See the clip; no result was recorded.", [VID/"reach_scripted/fix/knee_up_left_noyaw.mp4", VID/"reach_scripted/fix/knee_up_left_hold_height.mp4"]),
    ("X", "high knee, locked stance", "Stance legs locked.", "Falls.", [VID/"reach_scripted/fix/knee_up_left_locked_stance_FALLS.mp4"])]),
  ("Step demos: crawl from primitives", "2026-12-11", [
    ("X", "open loop", "Shift, lift, curl, extend, lean played open loop.", "Open-loop playback; no result was recorded beyond the clip.", [VID/"reach_scripted/fix/step_demo_v1.mp4"]),
    ("X", "closed loop, forward", "Re-planned per step from the simulated state.", "4/9 real lifts.", [VID/"reach_scripted/fix/step_demo_cl.mp4"]),
    ("X", "nominal", "Feet back to their nominal places each step.", "6/9 lifts, about 7.5 cm.", [VID/"reach_scripted/fix/step_nominal.mp4", VID/"reach_scripted/fix/step_nominal_numbered.mp4"]),
    ("V", "tuck", "Tuck the foot in, push the trunk, foot back out.", "9/9 lifts, about 12 cm in 3 cycles, 14 cm sideways drift.", [VID/"reach_scripted/fix/step_tuck.mp4", VID/"reach_scripted/fix/step_tuck_numbered.mp4"]),
    ("X", "arc v1-v4", "One continuous arc step per foot, optional inward pull, heading hold, cycle correction.", "Superseded by the 2D planner; no result was recorded beyond the clips.", sorted((VID/"reach_scripted/fix").glob("step_arc_v*.mp4"))),
    ("X", "unload u1-u2", "Shift weight off the foot until it carries < 10 % (measured), then step.", "The load gate never unlocks (13-20 % stays on the foot).", sorted((VID/"reach_scripted/fix").glob("step_unload_u*.mp4"))),
    ("X", "walk w1-w3", "Shifts never move the trunk back, lean forward when free, tail unload at 20 deg.", "Superseded by the 2D planner; no result was recorded beyond the clips.", sorted((VID/"reach_scripted/fix").glob("step_walk_w*.mp4")))]),
  ("Imitation on the five-servo tail (r34)", "2026-12-11", [
    ("V", "r34", "Imitate the noyaw key poses, 4000 it.", "Rear 93-94 %, left outward 86 %, right outward 11 %, inward 0 %; 0 falls.", sorted((VID/"r34").glob("*.mp4"), key=it_of))]),
  ("Human crawl reference", "2026-12-12", [
    ("V", "human skeleton", "Pose landmarks from a human crawl video.", "Reference for the leg order.", [VID/"human/crawl_skeleton.mp4"])]),
]

RL_RUNS = [
  ("Walk imitation r35", "X", "r35", "Imitate the 30 s tri_walk reference (joints, trunk, xy, heading, contacts), 3000 it, RTX 3060.",
   RL / "2026-12-12_01-10-26_r35/eval", "Tracks the joints but only the tail lifts; travels about 2 cm."),
  ("Walk imitation r36", "V", "r36", "V2: wider position term (std 8 cm), pay when the reference foot is really up, entropy 0.02, random spawn yaw, 3000 it.",
   RL / "2026-12-12_03-35-49_r36/eval", "Walks the reference: every robot 10.6-13.1 cm whatever its spawn yaw."),
  ("Walk imitation r37", "X", "r37", "V3: as r36 but spawned on the reference start pose, 3000 it.",
   RL / "2026-12-12_05-54-34_r37/eval", "Dragged the main feet early, lifts by 2000; travels less than r36 with a steady 6 cm drift to the right."),
  ("RL V4 r38: stride 80 x1 reference", "X", "r38", "V4 on the tri_walk stride 80 x1 reference: looping cycle (walks past the reference), spawn-frame targets, tail lift x2, knock-knee penalty, friction 0.8-1.6, no base velocity in the actor; 4096 envs, 2000 it on an RTX 5090.",
   VID / "walk_imitate/r38", "Matches the reference travel with every foot lifting, tail included, but the tail leg twists a lot (user review: dropped)."),
  ("RL V4 r38b: 8192 envs", "V", "r38b", "As r38 with 8192 envs and 1000 it (same number of samples).",
   VID / "walk_imitate/r38b", "Learns faster than r38 per sample; travels 16 % farther than the reference."),
  ("RL V4 r39: stride 80 x1.5 reference", "V", "r39", "As r38b on the x1.5 reference (8192 envs, 1000 it).",
   VID / "walk_imitate/r39", "Best walk so far (user review): about 10 mm/s, every foot lifts. All 16 robots drift right 1-22 cm, traced to the looped x1.5 cycle travelling 11.5 mm sideways per loop (fixed in V5, r40)."),
  ("RL V4 r38s: r38 + tail twist penalty", "V", "r38s", "r38 exactly (x1 reference, 4096 envs, 2000 it) plus tail_twist -0.05: squared speed of rear hip yaw, hip roll and T-bar roll, x1 with the tail foot down, x0.25 while it swings.",
   VID / "walk_imitate/r38s", "Tail twist 0.52 / 0.56 rad/s (down / swinging) against r38's 0.58 / 0.77; drift 1.3 cm (r38 3.3); travel and lifts unchanged."),
  ("RL V4 r39s: r39 + tail twist penalty", "X", "r39s", "r39 exactly (x1.5 reference, 8192 envs, 1000 it) plus the same tail_twist term.",
   VID / "walk_imitate/r39s", "Tail twist 0.51 / 0.59 rad/s against r39's 0.59 / 0.52; still drifts right 11 cm like r39."),
  ("RL V5 r40: straightened loop", "V", "r40", "r39's setup (x1.5 reference, 8192 envs, 1000 it) with the looped cycle's sideways travel removed.",
   VID / "walk_imitate/r40", "Drift halved (6.5 cm against r39's 11.5), still to the right; every foot lifts, 0 falls."),
  ("RL V5 r41: uneven ground", "V", "r41", "Fine-tuned from r39 for 500 it on uneven ground: a third flat, bumps up to 8 mm on a 2.5 cm grid, waves up to 1 cm; straightened loop.",
   VID / "walk_imitate/r41", "On the same ground r39 lifts its feet 62-77 % and makes 32.9 cm with 3/16 falls; r41 lifts 92-98 % and makes 45-47 cm with 2/16 falls. Drift grows to 19.6 cm at 1499."),
  ("RL V6/V7 r42, r43: heading terms", "X", "r43", "r42: loop heading change removed, sideways width 3 cm; r43: heading weight 3, std 0.05 rad.",
   rl_eval_dir("r43"), "Still turns -30 deg over 38 s: a narrow exp() heading term goes flat once the error is large."),
  ("RL spin r44: counter-clockwise", "V", "r44", "Spin-in-place imitation of tri_walk's 30 deg/cycle spin, rotating loop, 8192 envs, 1000 it.",
   rl_eval_dir("r44"), "Turns +134 deg in 40 s (reference +129), 0 falls, every foot lifts."),
  ("RL spin r45/r45b: clockwise", "X", "r45b", "Same for the clockwise reference (r45b: +500 it).",
   rl_eval_dir("r45b"), "Only -61 deg of -129: the clockwise reference drifted 50 mm per cycle and the narrow heading term went flat."),
  ("RL V8 r46: squared heading cost", "X", "r46", "V6 + heading_sq -2.0.",
   rl_eval_dir("r46"), "Still turns -37 deg."),
  ("RL V9 r47: loose joint tracking", "V", "r47", "V8 + joint tracking loosened (weight 1, std 0.3).",
   rl_eval_dir("r47"), "Drift 2.9 cm, trunk -5 deg on average (-31..+13)."),
  ("RL spin r48: clockwise on the mirrored reference", "V", "r48", "Spin-V2 (squared heading cost) on the counter-clockwise reference mirrored left/right.",
   rl_eval_dir("r48"), "Turns -134 deg (reference -129), 0 falls: both directions now match."),
  ("RL r49: symmetrised reference from scratch", "X", "r49", "V8 on the symmetrised x1.5 reference (a cycle followed by its mirror), from scratch.",
   rl_eval_dir("r49"), "Over 40 s: trunk -47 deg, drift 9.9 cm."),
  ("RL r50: r39 on the symmetrised reference", "V", "r50", "r39 fine-tuned 500 it on the symmetrised reference.",
   rl_eval_dir("r50"), "Drift 3.5 cm, trunk -12 deg (r39 -21) at the same speed as r39 (about 11 mm/s)."),
  ("RL r51/r52: faster references", "V", "r52", "r51: reference x1.3 from r39; r52: reference x1.6 from r50.",
   rl_eval_dir("r52"), "r52 at 1900: about 17 mm/s, drift 5 cm, trunk -9 deg; later checkpoints turn more."),
  ("RL V10 r54/r55: heading error observed", "V", "r55", "The policy sees its heading error (IMU yaw since the start minus the plan) as (sin, cos). r55: reference x1.6.",
   rl_eval_dir("r55"), "Heading held: every robot within 1-2 deg of the reference. About 20 mm/s, but it crabs 11 cm to the left."),
  ("RL V11 r56: squared sideways cost", "V", "r56", "r55 + lateral_sq -50 (sideways error across the walk, squared), 500 it on Vast RTX 2060S.",
   rl_eval_dir("r56"), "Best at 1200: 0/16, 77.3 cm in 40 s (~19 mm/s), drift 6.2 cm (r55 11), trunk +2 deg, right foot lifts 100 % (r55 58 %)."),
  ("RL V11 r59: uneven ground", "V", "r59", "r56 checkpoint 1200 fine-tuned 500 it on uneven ground (bumps up to 8 mm), RunPod A4500.",
   rl_eval_dir("r59"), "Best at 1500: 0/16, 66.6 cm (~17 mm/s), drift 4.5 cm, trunk +1 deg, lifts 95/93/93 %. Other checkpoints 0-3 falls."),
  ("RL omni r58: eight directions, body heading held", "V", "r58", "New MultiWalkCommand: one tri_walk --dir reference per 45 deg (135/270/315 mirrored), one per episode, travel direction observed. 1000 it from scratch.",
   rl_eval_dir("r58"), "Random directions: 0/16 falls, 22-40 cm in 40 s (6-10 mm/s), trunk +2 deg. Direction 0: 23.6 of 26.1 cm, drift 2.8 cm. Slow because the direction references are x1."),
  ("RL omni r60: references x1.6", "V", "r60", "r58 fine-tuned 600 it on the direction references time-scaled x1.6.",
   rl_eval_dir("r60"), "Random directions: 0/16, mean 51.5 cm in 40 s (~13 mm/s), trunk +1 deg, lifts 90/98/100 %."),
  ("RL omni r62: loop start fixed", "V", "r62", "r61 fine-tuned 600 it after picking a better looped cycle in the 0, 45 and 315 references (loop_from_step).",
   rl_eval_dir("r62"), "Best at 2499: 0 falls and >= 90 % lifts in all 8 directions, 16.6-28.7 mm/s (mean 21.2), mean 3.8 deg off course."),
  ("RL omni r61: references x2.4", "V", "r61", "r60 fine-tuned 600 it on the direction references time-scaled x2.4 (tri_walk x1.5 falls in 5 of 8 directions).",
   rl_eval_dir("r61"), "Best at 1900: 0/16 in every direction, ~20 mm/s on average; sideways/backward 25-29 mm/s, forward 16 mm/s (6 deg right); forward diagonals 45/315 only 5-9 mm/s, one front foot lifts 16 %."),
]


def encode(src: Path, name: str) -> str:
  dst = OUT / f"{name}.mp4"
  if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
    subprocess.run(["nice", "-n", "10", "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-an",
                    "-vf", "scale=360:-2,fps=20", "-c:v", "libx264", "-crf", "33", "-preset", "veryfast",
                    "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], check=True)
  jpg = dst.with_suffix(".jpg")  # poster: a frame from the middle of the clip
  if not jpg.exists() or jpg.stat().st_mtime < dst.stat().st_mtime:
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(dst)],
                               capture_output=True, text=True).stdout.strip() or 0)
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", f"{dur / 2:.2f}", "-i", str(dst),
                    "-frames:v", "1", "-q:v", "5", str(jpg)], check=True)
  return dst.name


def stamp(p: Path) -> str:
  import datetime
  return datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")


# ---- page header: representative models and the two-leg speed chart ----------------------
SUMMARY = [  # (mode, model, result, status) - hand-kept, newest decisions
  ("[3 legs] omni walk", "r86 model_3497", "0 falls in all 8 directions, 31-56 mm/s (mean 47.8), 2.3 deg off course",
   "Chosen. Open: sideways foot slip (90 deg: 37 % of travel); no turning; flat ground only; re-check on the two-way tail knee model"),
  ("[2 legs] walk", "r67 model_3896", "top 0.52 m/s, 0 falls; turns, backward and sideways work",
   "Main two-leg policy. Overshoots slow commands (0.12 -> 0.22 m/s); knee RMS 0.45 N m; stands bow-legged (hip yaw -69 / +37 deg). r95 (cadence) did not fix the overshoot"),
  ("[2 legs] dash", "r87 model_4695", "top 0.655 m/s, 0 falls",
   "Speed probe only: heading drifts at low speed, weak backward / left turn, twice the body shake, knee RMS 0.48 N m"),
  ("[3 -> 2 legs] stand-up", "r97 model_4898", "upright (roll -6, pitch -9 deg), user tail pose within ~20 deg, CoM over the feet; uneven ground 56 % at the hardest row",
   "Legs touch each other; r92 model_3996 is the uneven-ground best (98 %) but with a curled tail and the CoM behind"),
  ("[any fall -> 3 legs] recovery", "r91 model_3097", "100 % back up from lying still, airborne 4 %, no jitter; catches falls from two legs too",
   "Gets up fast (~0.4 s)"),
  ("[2 -> 3 legs] sit down", "-", "not trained", "Needed by the supervisor (now: fall or reset)"),
]
SPEED_RUNS = [("r64", "r64/eval/model_3097.md"), ("r67", "r67/eval/model_3896.md"), ("r87", "r87/eval/model_4695.md"), ("r95", "r95/eval/model_4695.md")]


def speed_series():
  out = []
  for name, rel in SPEED_RUNS:
    f = CKPT / rel
    if not f.exists():
      continue
    pts = [(float(m[1]), float(m[2]), float(m[3])) for m in
           re.finditer(r"^\| forward ([\d.]+) \|[^|]*\| ([-\d.]+) ± ([\d.]+) \|", f.read_text(), re.M)]
    out.append({"name": name, "pts": pts})
  return out


def main():
  OUT.mkdir(exist_ok=True)
  exps = []
  # tri_walk
  tags = sorted({p.stem.removeprefix("tri_walk_") for d in (TW, TW5) for p in d.glob("tri_walk_*.mp4")} - {"camtest"})
  for rx, title in TW_EXPS:
    mine = [t for t in tags if re.match(rx, t)]
    tags = [t for t in tags if t not in mine]
    if not mine:
      continue
    vers, when = [], ""
    for t in mine:
      src = TW_TITLED / f"tri_walk_{t}.mp4"
      if not src.exists():
        src = tw_file(f"tri_walk_{t}.mp4")
      res, ok = tw_result(t)
      v = "V" if (t in TW_VERDICT_V or (ok and t not in TW_VERDICT_X)) else "X"
      when = max(when, stamp(tw_file(f"tri_walk_{t}.mp4")))
      vers.append({"v": v, "name": t, "what": tw_params(t), "res": res,
                   "clips": [{"f": encode(src, f"tw_{t}"), "cap": ""}]})
    exps.append({"title": title, "when": when, "kind": "Scripted gait (tri_walk.py)", "versions": vers})
  # RL walk imitation
  for title, verdict, name, what, ev, note in RL_RUNS:
    clips, when, last = [], "", ""
    for mp4 in sorted(list(ev.glob("model_*_walk.mp4")) + list(ev.glob("model_*_walk_fall.mp4")), key=it_of):
      it = it_of(mp4)
      r = rl_md(ev / f"model_{it}_walk.md")
      last = r or last
      cap = f"iteration {it}, a fall" if mp4.stem.endswith("_fall") else f"iteration {it}" + (f": {r}" if r else "")
      clips.append({"f": encode(mp4, f"{name}_{mp4.stem}"), "cap": cap})
      when = max(when, stamp(mp4))
    exps.append({"title": title, "when": when, "kind": "RL", "versions": [
      {"v": verdict, "name": name, "what": what, "res": note + (f" Last checkpoint: {last}." if last else ""), "clips": clips}]})
  # older hand-written work
  for title, day, vers in OLD:
    out, when = [], day + " 00:00"
    for v, name, what, res, files in vers:
      files = [f for f in files if f.exists()]
      for f in files:
        when = max(when, stamp(f))
      out.append({"v": v, "name": name, "what": what, "res": res,
                  "clips": [{"f": encode(f, re.sub(r"[^a-z0-9_]+", "_", f"{name}_{f.stem}".lower())), "cap": f.stem.replace("_", " ")} for f in files]})
    exps.append({"title": title, "when": when, "kind": "RL" if any(c in title for c in ("r1", "r2", "r3", "Crawl", "Lean", "Reach", "Biped", "Stand-up", "RL omni")) else "Scripted", "versions": out})
  exps.sort(key=lambda e: e["when"], reverse=True)
  (HERE / "data.js").write_text("window.TIMELINE = " + json.dumps(exps, indent=0, ensure_ascii=False) + ";\n" +
                                 "window.SUMMARY = " + json.dumps(SUMMARY, ensure_ascii=False) + ";\n" +
                                 "window.SPEED = " + json.dumps(speed_series()) + ";\n")
  n = sum(len(c["clips"]) for e in exps for c in e["versions"])
  print(f"{len(exps)} experiments, {sum(len(e['versions']) for e in exps)} versions, {n} clips")


if __name__ == "__main__":
  main()
