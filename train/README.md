# train: mjlab tasks for the tripod

| task | what |
|---|---|
| `Mjlab-Crawl-Flat-Tripod` | crawl on 3 legs (SPIDER stance) following velocity commands, flat ground |

Algorithm and alternatives: see [METHODS.md](METHODS.md).

The robot model is the frozen release `robots/tripod/releases/0.1.0/`
(override with `TRIPOD_MODEL=/path/to/robot.xml`).

## Setup

```bash
cd train
uv sync                      # mjlab 1.3.0, torch 2.9.1, warp 1.12.0
uv run list-envs | grep Tripod
uv run python scripts/check_env.py            # builds the task on CPU, steps it
```

## Train

```bash
# GPU (laptop RTX 3050: 1024-2048 envs; desktop: 4096)
uv run train Mjlab-Crawl-Flat-Tripod --env.scene.num-envs 2048 \
  --agent.logger tensorboard
# CPU smoke test (~5-10 min, checks the pipeline only, learns nothing useful)
uv run train Mjlab-Crawl-Flat-Tripod --gpu-ids None --env.scene.num-envs 32 \
  --agent.max-iterations 20 --agent.save-interval 10 --agent.logger tensorboard
```

Runs land in `logs/rsl_rl/tripod_crawl/<date>_<name>/` (checkpoints `model_N.pt`).

Kaggle (free T4): see [kaggle/README.md](kaggle/README.md). Rented GPU server: see [REMOTE.md](REMOTE.md).

## Watch training

| how | command | cost |
|---|---|---|
| Curves (reward terms, episode length, terminations) | `uv run tensorboard --logdir logs` then open http://localhost:6006 | negligible |
| Video of the newest checkpoint (headless mp4) | `MUJOCO_GL=egl uv run python scripts/record_policy.py` | 1 robot for ~11 s, a few seconds of compute |
| Live 3D viewer in the browser, switch to newer checkpoints while training runs | `uv run play Mjlab-Crawl-Flat-Tripod --checkpoint-file logs/rsl_rl/tripod_crawl/<run>/model_N.pt --viewer viser` | 1 extra simulated robot + browser; small, but uses some GPU memory |
| Videos recorded during training | add `--video True --video-interval 12000` to `train` | renders 1 robot every N steps, a few % slower |

What to look at in TensorBoard:
- `Episode_Reward/track_linear_velocity` and `track_angular_velocity` rising: the task is being learned.
- `Episode_Termination/fell_over` falling and the mean episode length rising.
- every penalty term (`foot_*`, `action_rate_l2`, `self_collisions`, `body_ground`, `dof_pos_limits`) stays <= 0.
- total reward can rise on regularizers alone while the robot does not move: always check the tracking terms and a video.
