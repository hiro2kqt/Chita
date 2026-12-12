"""Mirror walk references left <-> right (through the robot's x-z plane).

python scripts/ref_mirror.py EXP_DIR check FILE           FK check: mirrored poses put the feet at the mirrored places
python scripts/ref_mirror.py EXP_DIR mirror IN OUT        OUT = mirror image of IN (e.g. a clockwise spin from a counter-clockwise one)
python scripts/ref_mirror.py EXP_DIR sym IN OUT           OUT = IN up to its steady cycle, then that cycle followed by its mirror
                                                          (a two-cycle loop: 3-2-1 then 3-1-2), so the gait has no handedness
"""
import json, re, sys, copy, numpy as np
from pathlib import Path
sys.path.insert(0, "scripts")
import reach_keyframes as K


def mirror_x(x, names):
  x = np.array(x, float).copy()
  out = x.copy()
  out[1] = -x[1]
  out[3], out[4], out[5] = -x[3], x[4], -x[5]
  idx = {n: i for i, n in enumerate(names)}
  for n, i in idx.items():
    src = n.replace("left_", "TMP_").replace("right_", "left_").replace("TMP_", "right_")
    v = x[6 + idx[src]]
    if any(k in n for k in ("_yaw", "_roll")):
      v = -v
    out[6 + i] = v
  return out


def seg_step(seg):
  m = re.match(r"step (\d+):", seg["phase"])
  return int(m[1]) if m else 0


def mirror_seg(seg, names, swap):
  s = copy.deepcopy(seg)
  s["waypoints"] = [mirror_x(w, names).round(5).tolist() for w in seg["waypoints"]]
  if s["foot"] is not None:
    s["foot"] = swap[s["foot"]]
  return s


def main():
  E, cmd = Path(sys.argv[1]), sys.argv[2]
  data = json.loads((E / sys.argv[3]).read_text())
  names = data["joint_names"]
  swap = {0: 1, 1: 0, 2: 2}
  if cmd == "check":
    pl = K.Robot(E / "scene.xml")
    worst = 0.0
    for seg in data["segments"][::5]:
      for w in seg["waypoints"][:1]:
        pl.set(pl.qpos(np.array(w))); S = pl.soles().copy()
        pl.set(pl.qpos(mirror_x(w, names))); M = pl.soles().copy()
        exp = S[[1, 0, 2]] * np.array([1, -1, 1])
        worst = max(worst, float(np.abs(M - exp).max()))
    print(f"worst foot mismatch {1000 * worst:.3f} mm")
    return
  segs = data["segments"]
  if cmd == "mirror":
    data["segments"] = [mirror_seg(s, names, swap) for s in segs]
    data["source"] = data.get("source", "") + " | mirrored"
  elif cmd == "sym":
    steps = [seg_step(s) for s in segs]
    feet = {}
    for s, k in zip(segs, steps):
      if s["foot"] is not None and k:
        feet.setdefault(k, s["foot"])
    a = next(k for k in sorted(feet) if k >= 6 and len({feet.get(k), feet.get(k + 1), feet.get(k + 2)}) == 3)
    cyc = [s for s, k in zip(segs, steps) if a <= k < a + 3]
    pre = [s for s, k in zip(segs, steps) if k < a]
    # the mirrored cycle starts where the original cycle ends: shift its base xy
    # the cycle starts at the pose before its first segment (playback interpolates from there)
    end = np.array(cyc[-1]["waypoints"][-1]); start = np.array(pre[-1]["waypoints"][-1])
    mir = [mirror_seg(s, names, swap) for s in cyc]
    m0 = mirror_x(start, names)
    off = end[:2] - m0[:2]
    for s in mir:
      s["waypoints"] = [(np.array(w) + np.r_[off, np.zeros(len(w) - 2)]).round(5).tolist() for w in s["waypoints"]]
      k = seg_step(s)
      s["phase"] = re.sub(r"step (\d+):", f"step {k + 3}:", s["phase"])
    # one more original cycle so the loop finder sees 6 steps followed by a seventh
    end2 = np.array(mir[-1]["waypoints"][-1])
    tail = copy.deepcopy(cyc)
    off2 = end2[:2] - start[:2]
    for s in tail:
      s["waypoints"] = [(np.array(w) + np.r_[off2, np.zeros(len(w) - 2)]).round(5).tolist() for w in s["waypoints"]]
      k = seg_step(s)
      s["phase"] = re.sub(r"step (\d+):", f"step {k + 6}:", s["phase"])
    data["segments"] = pre + cyc + mir + tail
    data["source"] = data.get("source", "") + f" | symmetrised: steps {a}-{a + 2} then their mirror"
    data["loop_steps"] = 6
  (E / sys.argv[4]).write_text(json.dumps(data, indent=0))
  print(f"wrote {sys.argv[4]}: {len(data['segments'])} segments")


if __name__ == "__main__":
  main()
