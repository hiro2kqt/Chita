"""Check walk references for left/right bias: trunk yaw drift, sideways travel per cycle, and
mirror symmetry of the main feet relative to the trunk (FK of the reference poses)."""
import json, sys, numpy as np, mujoco
sys.path.insert(0, "scripts")
import reach_keyframes as K
from pathlib import Path
from mjlab_tripod.tasks.walk_imitate import build_walk, find_cycle

E = Path(sys.argv[1])
pl = K.Robot(E / "scene.xml")
m = mujoco.MjModel.from_xml_path(str(E / "robot.xml"))
jn = [m.joint(j).name for j in range(1, m.njnt)]
for name in sys.argv[2:]:
    path = E / name
    data = json.loads(path.read_text())
    Q, Z, G, XY, YAW, F, U, S = build_walk(path, jn, 0.02)
    a, b = find_cycle(F, S, 6)
    D = XY[b] - XY[a]
    print(f"== {name}: {len(Q) * 0.02:.0f} s, cycle steps {S[a]}-{S[b - 1]} ({(b - a) * 0.02:.1f} s)")
    print(f"   cycle travel {1000 * D[0]:+.1f} / {1000 * D[1]:+.1f} mm, cycle yaw {np.degrees(YAW[b] - YAW[a]):+.2f} deg, "
          f"yaw start/end {np.degrees(YAW[0]):+.1f}/{np.degrees(YAW[-1]):+.1f} deg")
    # FK on the reference poses inside the cycle: feet relative to the trunk, in the trunk frame
    rel = {0: [], 1: [], 2: []}
    for seg in data["segments"]:
        for w in seg["waypoints"]:
            x = np.array(w)
            pl.set(pl.qpos(x))
            R = pl.d.xmat[pl.m.body("trunk_base").id].reshape(3, 3)
            c = pl.d.xpos[pl.m.body("trunk_base").id]
            for f, sp in enumerate(pl.soles()):
                rel[f].append(R.T @ (sp - c))
    L, Rr, T = (np.array(rel[i]) for i in range(3))
    print(f"   left foot mean  x {1000 * L[:, 0].mean():+.1f} y {1000 * L[:, 1].mean():+.1f} mm")
    print(f"   right foot mean x {1000 * Rr[:, 0].mean():+.1f} y {1000 * Rr[:, 1].mean():+.1f} mm   (mirror of left would be y {-1000 * L[:, 1].mean():+.1f})")
    print(f"   tail foot mean  x {1000 * T[:, 0].mean():+.1f} y {1000 * T[:, 1].mean():+.1f} mm")
