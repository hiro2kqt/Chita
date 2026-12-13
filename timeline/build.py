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
  ("Biped r63: faster two-leg walk", "2026-12-13 12:40", [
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
    exps.append({"title": title, "when": when, "kind": "RL" if any(c in title for c in ("r1", "r2", "r3", "Crawl", "Lean", "Reach")) else "Scripted", "versions": out})
  exps.sort(key=lambda e: e["when"], reverse=True)
  (HERE / "data.js").write_text("window.TIMELINE = " + json.dumps(exps, indent=0, ensure_ascii=False) + ";\n")
  n = sum(len(c["clips"]) for e in exps for c in e["versions"])
  print(f"{len(exps)} experiments, {sum(len(e['versions']) for e in exps)} versions, {n} clips")


if __name__ == "__main__":
  main()
