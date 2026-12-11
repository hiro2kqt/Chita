# Training on a rented GPU server

Tested on Vast.ai (RTX 5090: ~134k env-steps/s at 8192 envs; laptop RTX 3050: ~21k).

## 1. Laptop: package the code

```bash
cd ~/octo && git pull
git bundle create /mnt/c/Users/<you>/octo.bundle --all
```

Upload `octo.bundle` to the server's home folder (MobaXterm SFTP panel, or
`scp -P <PORT> octo.bundle root@<IP>:~/`). The server gets a copy of the code,
not access to GitHub.

## 2. Server: check the GPU, install

```bash
nvidia-smi --query-gpu=name,power.limit,memory.total --format=csv
conda deactivate 2>/dev/null; deactivate 2>/dev/null
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
git clone ~/octo.bundle ~/octo && cd ~/octo/train && uv sync
```

A wrong power limit (RTX 5090 should be ~575-600 W) means a throttled card: destroy and rent another.

## 3. Benchmark (~2 min)

```bash
uv run train Mjlab-Crawl-Flat-Tripod --env.scene.num-envs 8192 \
  --agent.max-iterations 15 --agent.run-name bench 2>&1 | grep -E "Steps per second|Error"
```

## 4. Train

```bash
tmux new -s train
cd ~/octo/train
uv run train Mjlab-Crawl-Flat-Tripod --env.scene.num-envs 8192 \
  --agent.max-iterations 2000 --agent.run-name vast_v1 2>&1 | tee train.log
```

Detach: `Ctrl+B` then `D`. Reattach: `tmux attach -t train`.
Vast images start tmux on login: skip `tmux new` there (nesting is refused).
Inside tmux, a new window is `Ctrl+B` then `C`; a new session is `Ctrl+B`, `:`, `new`;
switch with `Ctrl+B` then `S`.

Env count: 8192 is enough on an RTX 5090 (GPU-Util ~83%, 18 GB VRAM at 16384).
Same machine (EPYC 9655), 10 iterations: 8192 envs 127k steps/s, 16384 envs 117k.
More envs past saturation is slower, so use 8192.
One iteration = num_envs x 24 steps; the velocity curriculum steps up at iteration 1500.

## 5. Monitor

```bash
watch -n 1 nvidia-smi
scripts/progress.sh train.log 50          # table: tracking, progress, gait, foot height, falls, std
tail -f ~/octo/train/train.log | grep --line-buffered -E "Learning iteration|Mean reward|track_linear|fell_over|ETA"
cd ~/octo/train && uv run tensorboard --logdir logs --port 6006
```

TensorBoard on the laptop: `ssh -N -L 6006:localhost:6006 -p <PORT> root@<IP>`, then
open http://localhost:6006.

## 6. Evaluate (numbers + one video per scenario)

```bash
uv run python scripts/eval_policy.py --checkpoint logs/rsl_rl/tripod_crawl/<run>/model_N.pt --envs 64
MUJOCO_GL=egl uv run python scripts/eval_policy.py --checkpoint <same> --envs 4 --video
```
Results in `<run>/eval/` (table, top-view paths, videos). The second command
overwrites the table with its 4-robot numbers: run it first, or keep a copy.

## 7. Collect and shut down

```bash
cd ~/octo/train && tar czf ~/tripod_logs.tgz logs train.log
```

Download `~/tripod_logs.tgz`, extract it into `train/` on the laptop, then **destroy**
the instance (a stopped instance still bills for disk).

## Continue training from a checkpoint (fine-tune)

`policies/` holds committed checkpoints (CPU tensors, load on any device).
Rewards may change between versions; observations must not, or loading fails.

```bash
cd ~/octo/train
mkdir -p logs/rsl_rl/tripod_crawl/v5_base
cp policies/crawl_v5_model_2398.pt logs/rsl_rl/tripod_crawl/v5_base/model_2398.pt
uv run train Mjlab-Crawl-Flat-Tripod-Finetune --env.scene.num-envs 8192 \
  --agent.resume True --agent.load-run v5_base --agent.load-checkpoint model_2398.pt \
  --agent.max-iterations 800 --agent.run-name vast_v6 2>&1 | tee train_v6.log
```

The `-Finetune` task starts with the full command ranges (the curriculum
counter restarts at 0 on resume) and drops the forward-only envs, so every
resampled command can include a yaw rate.
`--agent.max-iterations` counts the extra iterations.

## Lean task (walk in any direction with a commanded body tilt)

New observation, so it trains from scratch. Max tilt ramps 5 -> 30 deg from
iteration 300 to 1500 (the `max_tilt` column). Entropy defaults to 0.02 for this
task; override with `--agent.algorithm.entropy-coef`.

Two runs side by side on one GPU (the sim is single-thread bound, so two
processes get more total steps/s than one); one per tmux window:

```bash
cd ~/octo/train
uv run train Mjlab-Lean-Flat-Tripod --env.scene.num-envs 4096 --agent.max-iterations 4000 \
  --agent.run-name vast_lean_v2_e02 2>&1 | tee train_lean_v2_e02.log
uv run train Mjlab-Lean-Flat-Tripod --env.scene.num-envs 4096 --agent.max-iterations 4000 \
  --agent.algorithm.entropy-coef 0.03 --agent.run-name vast_lean_v2_e03 2>&1 | tee train_lean_v2_e03.log
for f in train_lean_v2_e0*.log; do echo $f; scripts/progress.sh $f 100 | tail -3; done
```

Evaluate (every walk x level / 15 / 30 deg in 8 directions; then a video tour,
`--tour full` is ~6 min with every walk x lean, text overlay on each frame):

```bash
R=$(ls -d logs/rsl_rl/tripod_crawl/*_vast_lean_v2_e02)
uv run python scripts/eval_lean.py --checkpoint $R/model_3999.pt --robots 8
MUJOCO_GL=egl uv run python scripts/eval_lean.py --checkpoint $R/model_3999.pt --video-only --tour full
tar czf ~/tripod_lean_v2_e02.tgz $R train_lean_v2_e02.log
```

## Lean v3 (fine-tune lean_v2 for a cleaner gait)

```bash
cd ~/octo/train
mkdir -p logs/rsl_rl/tripod_crawl/lean_v2_base
cp policies/lean_v2_model_3999.pt logs/rsl_rl/tripod_crawl/lean_v2_base/model_3999.pt
uv run train Mjlab-Lean-Flat-Tripod-Finetune --env.scene.num-envs 4096 \
  --agent.resume True --agent.load-run lean_v2_base --agent.load-checkpoint model_3999.pt \
  --agent.max-iterations 1500 --agent.run-name vast_lean_v3 2>&1 | tee train_lean_v3.log
```

`eval_lean.py` also prints a gait table (level body): per-foot ground time,
step rate, stance slip and heading twist.

## Slow lean crawl (r20)

```bash
uv run train Mjlab-Lean-Slow-Flat-Tripod --env.scene.num-envs 4096 --agent.max-iterations 4000 \
  --agent.run-name r20 2>&1 | tee train_r20.log
uv run python scripts/eval_lean.py --task Mjlab-Lean-Slow-Flat-Tripod --speed-scale 0.5 \
  --checkpoint <run>/model_N.pt --video-only --tour level
```

## Reach (r25)

```bash
uv run train Mjlab-Reach-Flat-Tripod --env.scene.num-envs 4096 --agent.max-iterations 4000 \
  --agent.run-name r25 2>&1 | tee train_r25.log
```

## Experiment models

`TRIPOD_MODEL` picks the robot model (default: the 0.1.0 release). Rear T-bar foot:

```bash
TRIPOD_MODEL=$HOME/octo/robots/tripod/experiments/t_foot/robot.xml \
  uv run train Mjlab-Reach-Flat-Tripod --env.scene.num-envs 4096 --agent.max-iterations 4000 --agent.run-name r32
```
Evaluate with the same variable set.
