# Cell 2 of 3: train. The full log goes to train.log; one summary line every 50 iterations.
import os, re, subprocess, time

NUM_ENVS = 2048        # T4 has 16 GB; 4096 also fits
MAX_ITERATIONS = 3000  # 2048 envs x 24 steps x 3000 = ~147M env steps
RUN_NAME = "kaggle_v1"

cmd = ["uv", "run", "train", "Mjlab-Crawl-Flat-Tripod",
       "--env.scene.num-envs", str(NUM_ENVS),
       "--agent.max-iterations", str(MAX_ITERATIONS),
       "--agent.logger", "tensorboard",
       "--agent.run-name", RUN_NAME] + os.environ.get("TRAIN_EXTRA", "").split()
keys = ["Steps per second", "Mean reward", "Mean episode length",
        "Episode_Reward/track_linear_velocity", "Episode_Reward/track_angular_velocity",
        "Episode_Termination/fell_over", "ETA"]
log_path = TRAIN / "train.log"


def show(it: int, vals: dict) -> None:
  print(f"it {it:5d} | " + " | ".join(f"{k.split('/')[-1]}={v}" for k, v in vals.items()), flush=True)


start = time.time()
it, last = -1, {}
with open(log_path, "w") as log:
  proc = subprocess.Popen(cmd, cwd=TRAIN, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1)
  for line in proc.stdout:
    log.write(line)
    m = re.search(r"Learning iteration (\d+)/", line)
    if m:
      if it >= 0 and it % 50 == 0:
        show(it, last)
      it, last = int(m.group(1)), {}
      continue
    for k in keys:
      if line.strip().startswith(k + ":"):
        last[k] = line.split(":", 1)[1].strip()
    if "Traceback" in line or "Error" in line:
      print(line, end="", flush=True)
  proc.wait()
if last:
  show(it, last)
print(f"exit code {proc.returncode}, {(time.time() - start) / 60:.1f} min")
if proc.returncode != 0:
  print("".join(open(log_path).readlines()[-60:]))
