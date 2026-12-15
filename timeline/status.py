"""Live training status page: which runs are queued, training, evaluating or done on the GPU pod.

Runs a small probe on the pod over ssh (alias `runpod`), then writes a static status.html that
reloads itself every minute. Open it locally (timeline/status.html or Y:\\octo\\timeline\\status.html).

  python3 timeline/status.py            # once
  python3 timeline/status.py --loop 60  # refresh every 60 s
"""
import argparse
import html
import json
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "status.html"
COPY = Path("/mnt/ssd1/octo/timeline/status.html")

# Planned runs: id -> (leg mode, what it tests). Runs found on the pod but not listed still show.
PLAN = {
  "r67": ("2 legs", "cadence: 1.2 Hz clock, joint speed penalty above 6 rad/s, from r64"),
  "r68": ("3 -> 2 legs", "stand-up V2: late tail-down penalty, two-leg stance bonus, from scratch"),
  "r69": ("2 legs", "speed control: forward commands up to 1.0 m/s only, from r64"),
  "r70": ("2 legs", "speed ablation: gait clock 1.6 Hz"),
  "r71": ("2 legs", "speed ablation: joint speed penalty above 9 rad/s"),
  "r72": ("2 legs", "cancelled (from r64); replaced by r78"),
  "r73": ("2 legs", "cancelled (from r64); replaced by r79"),
  "r74": ("2 legs", "cancelled (from r64); replaced by r80"),
  "r75": ("2 legs", "cancelled (from r64); replaced by r81"),
  "r77": ("2 legs", "control on r67: trained on, unchanged, commands up to 1.0 m/s"),
  "r78": ("2 legs", "on r67: nose-down lean free up to 25 deg"),
  "r79": ("2 legs", "on r67: free pelvis (main hip yaw) rotation"),
  "r80": ("2 legs", "on r67: crouch, trunk height free from 13 cm"),
  "r81": ("2 legs", "on r67: flight phase allowed"),
  "r82": ("2 legs", "on r67: track the velocity averaged over 0.5 s (sway and surge allowed)"),
  "r83": ("3 -> 2 legs", "stand-up V3: r68 + tail pulled straight back after the ramp, 500 iters"),
  "r84": ("3 legs", "omni: r62 + straighter loop cycle for 225/135 deg (loop_from_step 6 -> 13), 400 iters"),
  "r85": ("3 legs", "omni (a): r84 on references time-scaled x3.2 (was x2.4), 600 iters"),
  "r86": ("3 legs", "omni (c): r84, along-track position freed, travel speed paid, joints looser, 600 iters"),
  "r87": ("2 legs", "dash: top-speed probe from r67, paid for forward speed, flight/lean/crouch free, joint speed to the servo limit, 800 iters, after r88"),
  "r88": ("any fall -> 3 legs", "fall recovery from scratch: random orientation drop, random joints, back to SPIDER, 1500 iters, after r86"),
  "r89": ("any fall -> 3 legs", "r88 + start from a settled lying pose (bank), slow and calm terms, 800 iters"),
  "r90": ("3 -> 2 legs", "r83 + tail held still once up (Standup-V4), 500 iters"),
  "r91": ("any fall -> 3 legs", "r89 + no jumping: some part of the body always on the ground, 800 iters"),
  "r92": ("3 -> 2 legs", "r90 on uneven ground: bumps, steps, slopes, waves, terrain curriculum (Standup-V4-Rough), 1500 iters"),
  "r93": ("3 -> 2 legs", "r90 + user tail pose, tail may brush the ground, CoM over the feet (Standup-V5); stopped at 300 iters"),
  "r94": ("3 -> 2 legs", "r93 + L1 pull of the tail to the user pose (Standup-V6), 600 iters"),
  "r96": ("3 -> 2 legs", "r94 on uneven ground (Standup-V6-Rough); stopped at start: r94 stands tilted"),
  "r97": ("3 -> 2 legs", "r94 + upright trunk, height, leg symmetry, on uneven ground (Standup-V7-Rough), 1500 iters"),
  "r95": ("2 legs", "r67 + cadence follows the command (0.6 -> 1.4 Hz), commands to 0.65, knee torque cost (Biped-Cadence2), 800 iters"),
}

PROBE = r'''
import glob, json, os, re, subprocess, time
os.chdir("/workspace/octo/train")
now = time.time()
runs = {}
for log in glob.glob("train_r*.log"):
  rn = log[6:-4]
  txt = open(log, errors="ignore").read()
  it = re.findall(r"Learning iteration (\d+)/(\d+)", txt)
  eta = re.findall(r"ETA: ([\d:]+)", txt)
  rew = re.findall(r"Mean reward: ([-\d.]+)", txt)
  err = "Traceback" in txt
  d = glob.glob(f"logs/rsl_rl/*/*_{rn}")
  done = bool(d) and os.path.exists(f"{d[0]}/{rn}.done")
  ev = []
  if d:
    for f in sorted(glob.glob(f"{d[0]}/eval/*")):
      ev.append(os.path.basename(f))
  runs[rn] = dict(it=it[-1] if it else None, eta=eta[-1] if eta else None, rew=rew[-1] if rew else None,
                  age=now - os.path.getmtime(log), err=err, done=done, eval=ev, has_dir=bool(d))
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                      "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
procs = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
evaluating = re.findall(r"(?:eval_policy|servo_load)\.py .*?logs/rsl_rl/\S+?_(r\d+)/", procs)
print(json.dumps(dict(runs=runs, gpu=gpu, evaluating=evaluating)))
'''


def probe():
  r = subprocess.run(["ssh", "-o", "ConnectTimeout=10", "runpod", "python3", "-"], input=PROBE,
                     capture_output=True, text=True, timeout=60)
  if r.returncode != 0:
    raise RuntimeError(r.stderr.strip()[-300:] or "ssh failed")
  return json.loads(r.stdout)


def status_of(rn, info, evaluating):
  if info is None and PLAN.get(rn, ("", ""))[1].startswith("cancelled"):
    return "cancelled", "q"
  if info is None:
    return "queued", "q"
  if info["done"]:
    return "done", "d"
  if rn in evaluating:
    return "evaluating", "e"
  if info["err"] and info["age"] > 120:
    return "error", "x"
  if info["age"] < 180:
    return "training", "t"
  if info["it"] and info["it"][0] == info["it"][1] or (info["it"] and int(info["it"][0]) + 1 >= int(info["it"][1])):
    return "evaluating", "e"
  return "stopped", "x"


def render(data, error=None):
  now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
  rows = []
  if data:
    runs = data["runs"]
    ids = sorted(set(PLAN) | set(runs), key=lambda s: int(s[1:]))
    for rn in ids:
      info = runs.get(rn)
      if rn not in PLAN and not (info and info["has_dir"]):
        continue
      st, cls = status_of(rn, info, data["evaluating"])
      mode, what = PLAN.get(rn, ("?", ""))
      prog, pct = "", 0
      if info and info["it"]:
        a, b = map(int, info["it"])
        prog, pct = f"{a}/{b}", 100 * (a + 1) / b
      eta = info["eta"] if info and st == "training" else ""
      rew = info["rew"] if info and info["rew"] else ""
      ev = ", ".join(info["eval"]) if info else ""
      rows.append(
        f"<tr><td class=id>{rn}</td><td>{html.escape(mode)}</td><td><span class='s {cls}'>{st}</span></td>"
        f"<td><div class=bar><div style='width:{pct:.0f}%'></div></div><small>{prog}</small></td>"
        f"<td>{eta}</td><td>{rew}</td><td>{html.escape(what)}</td><td><small>{html.escape(ev)}</small></td></tr>")
  gpu = html.escape(data["gpu"]) if data else ""
  if gpu:
    n, u, m, t = [x.strip() for x in data["gpu"].split(",")]
    gpu = f"{html.escape(n)}: {u} % busy, {int(m) / 1024:.1f} / {int(t) / 1024:.0f} GB"
  err = f"<p class=err>Pod unreachable: {html.escape(str(error))}</p>" if error else ""
  return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="60">
<title>Chita runs: status</title>
<style>
body{{font:14px system-ui,sans-serif;margin:24px;color:#222;background:#fafafa}}
h1{{font-size:20px;margin:0 0 4px}} .meta{{color:#666;margin-bottom:16px}}
table{{border-collapse:collapse;background:#fff;width:100%}}
th,td{{padding:6px 10px;border-bottom:1px solid #e5e5e5;text-align:left;vertical-align:middle}}
th{{background:#f0f0f0;font-weight:600}} td.id{{font-weight:600;font-family:monospace}}
.s{{padding:2px 8px;border-radius:10px;font-size:12px;font-weight:600}}
.t{{background:#dbeafe;color:#1e40af}} .e{{background:#fef3c7;color:#92400e}}
.d{{background:#dcfce7;color:#166534}} .q{{background:#eee;color:#555}} .x{{background:#fee2e2;color:#991b1b}}
.bar{{width:120px;height:8px;background:#eee;border-radius:4px;overflow:hidden;display:inline-block;margin-right:6px}}
.bar div{{height:100%;background:#3b82f6}} .err{{color:#991b1b;font-weight:600}}
</style></head><body>
<h1>Chita training runs</h1>
<div class=meta>Updated {now} · {gpu} · reloads every minute</div>{err}
<table><tr><th>Run</th><th>Legs</th><th>Status</th><th>Progress</th><th>ETA</th><th>Mean reward</th>
<th>What it tests</th><th>Eval files</th></tr>
{''.join(rows)}
</table></body></html>
"""


def once():
  try:
    page = render(probe())
  except Exception as e:  # keep the last table readable when the pod is down
    page = render(None, e)
  OUT.write_text(page)
  if COPY.parent.exists():
    shutil.copy(OUT, COPY)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--loop", type=int, default=0, help="refresh every N seconds")
  a = ap.parse_args()
  while True:
    once()
    if not a.loop:
      break
    time.sleep(a.loop)


if __name__ == "__main__":
  main()
