"""List every 3-step cycle of the walk_dir{0,45}.json references: feet order, lifts from the tri_walk
log, cycle travel angle vs the travel direction, yaw change. Picks loop_from_step for walk_multi.
Usage: ref_cycles.py REFDIR [DIR ...] (with walk_dir*.json and ref_dir*.log)"""
import json, math, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "src")
from mjlab_tripod.tasks.walk_imitate import build_walk
R = Path(sys.argv[1])
for d in [int(x) for x in sys.argv[2:]] or (0, 45):
    p = R / f"walk_dir{d}.json"
    jn = json.loads(p.read_text())["joint_names"]
    Q, Z, G, XY, YAW, F, U, S = build_walk(p, jn, 0.02)
    lifts = {int(m[1]): int(m[2]) for m in re.finditer(r"^step +(\d+) foot \d: .*?lift (\d+) mm", (R / f"ref_dir{d}.log").read_text(), re.M)}
    steps = sorted(set(S.tolist()) - {0})
    foot = {k: int(F[(S == k) & (F < 3)][0]) for k in steps if ((S == k) & (F < 3)).any()}
    print(f"== dir {d}")
    for k in steps:
        if all(j in foot for j in range(k, k + 3)) and (k + 3) in steps and len({foot[k], foot[k+1], foot[k+2]}) == 3 and k >= 3:
            a, b = int(np.argmax(S == k)), int(np.argmax(S == k + 3))
            dx = XY[b] - XY[a]; ang = math.degrees(math.atan2(dx[1], dx[0])) - d
            print(f"start {k:2d}: feet {[foot[j]+1 for j in range(k, k+3)]} lifts {[lifts.get(j) for j in range(k, k+3)]} "
                  f"travel {np.hypot(*dx)*1000:5.1f} mm at {ang:+6.1f} deg, yaw {math.degrees(YAW[b]-YAW[a]):+5.1f} deg")
