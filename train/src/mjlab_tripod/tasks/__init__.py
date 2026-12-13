"""Task registration (discovered by mjlab through the mjlab.tasks entry point)."""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .crawl_env_cfg import tripod_crawl_flat_env_cfg
from .rl_cfg import tripod_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Crawl-Flat-Tripod",
  env_cfg=tripod_crawl_flat_env_cfg(),
  play_env_cfg=tripod_crawl_flat_env_cfg(play=True),
  rl_cfg=tripod_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Same task, started from a checkpoint (see train/REMOTE.md, "Continue training").
register_mjlab_task(
  task_id="Mjlab-Crawl-Flat-Tripod-Finetune",
  env_cfg=tripod_crawl_flat_env_cfg(finetune=True),
  play_env_cfg=tripod_crawl_flat_env_cfg(play=True),
  rl_cfg=tripod_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Walk in any direction while holding a commanded trunk tilt (lean_env_cfg.py).
from .lean_env_cfg import tripod_lean_flat_env_cfg  # noqa: E402

register_mjlab_task(
  task_id="Mjlab-Lean-Flat-Tripod",
  env_cfg=tripod_lean_flat_env_cfg(),
  play_env_cfg=tripod_lean_flat_env_cfg(play=True),
  # lean_v1 (0.01) settled at action std 0.13 by iteration 350 with a lopsided
  # one-leg-as-a-post stance; more exploration (smoothness terms guard jitter).
  rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02),
  runner_cls=VelocityOnPolicyRunner,
)

# lean_v3: fine-tune a lean checkpoint (full ranges from step 0, less exploration).
register_mjlab_task(
  task_id="Mjlab-Lean-Flat-Tripod-Finetune",
  env_cfg=tripod_lean_flat_env_cfg(finetune=True),
  play_env_cfg=tripod_lean_flat_env_cfg(play=True),
  rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.01),
  runner_cls=VelocityOnPolicyRunner,
)

# Walk upright on the two main legs, rear leg as a tail (biped_env_cfg.py).
from .biped_env_cfg import tripod_biped_flat_env_cfg  # noqa: E402

register_mjlab_task(
  task_id="Mjlab-Biped-Fast-Flat-Tripod",  # r63: forward commands up to 0.35 m/s
  env_cfg=tripod_biped_flat_env_cfg(fast=0.35),
  play_env_cfg=tripod_biped_flat_env_cfg(play=True, fast=0.35),
  rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.5),
  runner_cls=VelocityOnPolicyRunner,
)
from .standup_env_cfg import tripod_standup_flat_env_cfg  # noqa: E402

register_mjlab_task(
  task_id="Mjlab-Standup-Flat-Tripod",  # r66: three-leg stance -> two-leg stance
  env_cfg=tripod_standup_flat_env_cfg(),
  play_env_cfg=tripod_standup_flat_env_cfg(play=True),
  rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.5),
  runner_cls=VelocityOnPolicyRunner,
)
register_mjlab_task(
  task_id="Mjlab-Standup-V2-Flat-Tripod",  # r68: tail down after the ramp costs, two-leg stance pays
  env_cfg=tripod_standup_flat_env_cfg(late_tail=True),
  play_env_cfg=tripod_standup_flat_env_cfg(play=True, late_tail=True),
  rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.5),
  runner_cls=VelocityOnPolicyRunner,
)
register_mjlab_task(
  task_id="Mjlab-Biped-Cadence-Flat-Tripod",  # r67: 1.2 Hz gait clock, joint speed penalty above 6 rad/s
  env_cfg=tripod_biped_flat_env_cfg(fast=0.6, gait_freq=1.2, speed_limit=6.0),
  play_env_cfg=tripod_biped_flat_env_cfg(play=True, fast=0.6, gait_freq=1.2, speed_limit=6.0),
  rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.5),
  runner_cls=VelocityOnPolicyRunner,
)
for _v, _tag in ((0.6, "06"), (0.8, "08")):  # r64, r65: forward commands up to 0.6 / 0.8 m/s
  register_mjlab_task(
    task_id=f"Mjlab-Biped-Fast{_tag}-Flat-Tripod",
    env_cfg=tripod_biped_flat_env_cfg(fast=_v),
    play_env_cfg=tripod_biped_flat_env_cfg(play=True, fast=_v),
    rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.5),
    runner_cls=VelocityOnPolicyRunner,
  )

register_mjlab_task(
  task_id="Mjlab-Biped-Flat-Tripod",
  env_cfg=tripod_biped_flat_env_cfg(),
  play_env_cfg=tripod_biped_flat_env_cfg(play=True),
  # Two legs tip over under the crawl's initial action noise (std 0.8 x 0.3 rad):
  # episodes lasted ~14 steps. Falling early is fine (user); 0.5 keeps some
  # episodes long enough to learn from. Random actions: std 0.3 reset 0.18
  # times per 2 s, std 1.0 2.7 times.
  rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.5),
  runner_cls=VelocityOnPolicyRunner,
)

# r20: slow lean crawl (0.8 Hz clock, slower commands, no flicks, hips over the stance feet).
register_mjlab_task(
  task_id="Mjlab-Lean-Slow-Flat-Tripod",
  env_cfg=tripod_lean_flat_env_cfg(slow=True),
  play_env_cfg=tripod_lean_flat_env_cfg(play=True, slow=True),
  rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02),
  runner_cls=VelocityOnPolicyRunner,
)

# Balance on two feet by shifting the hips, reach the third foot out (reach.py).
from .reach_env_cfg import tripod_reach_flat_env_cfg  # noqa: E402

register_mjlab_task(
  task_id="Mjlab-Reach-Flat-Tripod",
  env_cfg=tripod_reach_flat_env_cfg(),
  play_env_cfg=tripod_reach_flat_env_cfg(play=True),
  # r25 (0.02): action std fell to 0.19 by iteration 400 without a single lift.
  rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.025),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Reach-Flat-Tripod-Finetune",
  env_cfg=tripod_reach_flat_env_cfg(finetune=True),
  play_env_cfg=tripod_reach_flat_env_cfg(play=True),
  rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.025),
  runner_cls=VelocityOnPolicyRunner,
)

# Reach by imitating precomputed key poses (imitate.py); for the t_foot model.
from .imitate_env_cfg import tripod_imitate_flat_env_cfg  # noqa: E402

register_mjlab_task(
  task_id="Mjlab-Imitate-Reach-Flat-Tripod",
  env_cfg=tripod_imitate_flat_env_cfg(),
  play_env_cfg=tripod_imitate_flat_env_cfg(play=True),
  rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.01, init_std=0.3),
  runner_cls=VelocityOnPolicyRunner,
)

# r35: follow the rolling-triangle crawl of scripts/tri_walk.py --export (walk_imitate.py).
# Registered only when its reference exists (WALK_KEYFRAMES).
from pathlib import Path as _Path  # noqa: E402

from .imitate_env_cfg import WALK_KEYFRAMES, tripod_walk_imitate_flat_env_cfg  # noqa: E402

if _Path(WALK_KEYFRAMES).exists():
  register_mjlab_task(
    task_id="Mjlab-Imitate-Walk-Flat-Tripod",
    env_cfg=tripod_walk_imitate_flat_env_cfg(),
    play_env_cfg=tripod_walk_imitate_flat_env_cfg(play=True),
    rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.01, init_std=0.3),
    runner_cls=VelocityOnPolicyRunner,
  )
  # r36: wider position reward, real-lift reward, more exploration
  register_mjlab_task(
    task_id="Mjlab-Imitate-Walk-V2-Flat-Tripod",
    env_cfg=tripod_walk_imitate_flat_env_cfg(v2=True),
    play_env_cfg=tripod_walk_imitate_flat_env_cfg(play=True, v2=True),
    rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.4),
    runner_cls=VelocityOnPolicyRunner,
  )
  # r48: spin with the squared heading cost (r45's narrow heading term went flat)
  register_mjlab_task(
    task_id="Mjlab-Imitate-Spin-V2-Flat-Tripod",
    env_cfg=tripod_walk_imitate_flat_env_cfg(v2=True, v4=True, spin=True, heading_sq=True),
    play_env_cfg=tripod_walk_imitate_flat_env_cfg(play=True, v2=True, v4=True, spin=True, heading_sq=True),
    rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.4),
    runner_cls=VelocityOnPolicyRunner,
  )
  # r58: omnidirectional walk (one reference per travel direction), V11 terms
  if all(_Path(WALK_KEYFRAMES).parent.joinpath(f"walk_omni_{d}.json").exists() for d in range(0, 360, 45)):
    register_mjlab_task(
      task_id="Mjlab-Imitate-Omni-Flat-Tripod",
      env_cfg=tripod_walk_imitate_flat_env_cfg(v2=True, v4=True, v5=True, straight=True, heading_sq=True,
                                               heading_obs=True, lat_sq=True, omni=True),
      play_env_cfg=tripod_walk_imitate_flat_env_cfg(play=True, v2=True, v4=True, v5=True, straight=True,
                                                    heading_sq=True, heading_obs=True, lat_sq=True, omni=True),
      rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.4),
      runner_cls=VelocityOnPolicyRunner,
    )
  # r59: V11 on uneven ground (fine-tuned from r56)
  register_mjlab_task(
    task_id="Mjlab-Imitate-Walk-V11-Rough-Tripod",
    env_cfg=tripod_walk_imitate_flat_env_cfg(v2=True, v4=True, v5=True, straight=True, heading_sq=True, heading_obs=True, lat_sq=True, rough=True),
    play_env_cfg=tripod_walk_imitate_flat_env_cfg(play=True, v2=True, v4=True, v5=True, straight=True, heading_sq=True, heading_obs=True, lat_sq=True, rough=True),
    rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.4),
    runner_cls=VelocityOnPolicyRunner,
  )
  # r56: V10 + squared sideways cost
  register_mjlab_task(
    task_id="Mjlab-Imitate-Walk-V11-Flat-Tripod",
    env_cfg=tripod_walk_imitate_flat_env_cfg(v2=True, v4=True, v5=True, straight=True, heading_sq=True, heading_obs=True, lat_sq=True),
    play_env_cfg=tripod_walk_imitate_flat_env_cfg(play=True, v2=True, v4=True, v5=True, straight=True, heading_sq=True, heading_obs=True, lat_sq=True),
    rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.4),
    runner_cls=VelocityOnPolicyRunner,
  )
  # r54/r55: V8 + heading error observed
  register_mjlab_task(
    task_id="Mjlab-Imitate-Walk-V10-Flat-Tripod",
    env_cfg=tripod_walk_imitate_flat_env_cfg(v2=True, v4=True, v5=True, straight=True, heading_sq=True, heading_obs=True),
    play_env_cfg=tripod_walk_imitate_flat_env_cfg(play=True, v2=True, v4=True, v5=True, straight=True, heading_sq=True, heading_obs=True),
    rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.4),
    runner_cls=VelocityOnPolicyRunner,
  )
  # r47: V8 + looser joint tracking
  register_mjlab_task(
    task_id="Mjlab-Imitate-Walk-V9-Flat-Tripod",
    env_cfg=tripod_walk_imitate_flat_env_cfg(v2=True, v4=True, v5=True, straight=True, heading_sq=True, loose_joints=True),
    play_env_cfg=tripod_walk_imitate_flat_env_cfg(play=True, v2=True, v4=True, v5=True, straight=True, heading_sq=True, loose_joints=True),
    rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.4),
    runner_cls=VelocityOnPolicyRunner,
  )
  # r46: V6 + squared heading-error cost
  register_mjlab_task(
    task_id="Mjlab-Imitate-Walk-V8-Flat-Tripod",
    env_cfg=tripod_walk_imitate_flat_env_cfg(v2=True, v4=True, v5=True, straight=True, heading_sq=True),
    play_env_cfg=tripod_walk_imitate_flat_env_cfg(play=True, v2=True, v4=True, v5=True, straight=True, heading_sq=True),
    rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.4),
    runner_cls=VelocityOnPolicyRunner,
  )
  # r44/r45: spin in place, V4 with a rotating loop + strong heading term
  register_mjlab_task(
    task_id="Mjlab-Imitate-Spin-Flat-Tripod",
    env_cfg=tripod_walk_imitate_flat_env_cfg(v2=True, v4=True, spin=True, heading=True),
    play_env_cfg=tripod_walk_imitate_flat_env_cfg(play=True, v2=True, v4=True, spin=True, heading=True),
    rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.4),
    runner_cls=VelocityOnPolicyRunner,
  )
  # r43: V6 + strong heading term
  register_mjlab_task(
    task_id="Mjlab-Imitate-Walk-V7-Flat-Tripod",
    env_cfg=tripod_walk_imitate_flat_env_cfg(v2=True, v4=True, v5=True, straight=True, heading=True),
    play_env_cfg=tripod_walk_imitate_flat_env_cfg(play=True, v2=True, v4=True, v5=True, straight=True, heading=True),
    rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.4),
    runner_cls=VelocityOnPolicyRunner,
  )
  # r42: V5 + loop heading straightened + tight sideways position term
  register_mjlab_task(
    task_id="Mjlab-Imitate-Walk-V6-Flat-Tripod",
    env_cfg=tripod_walk_imitate_flat_env_cfg(v2=True, v4=True, v5=True, straight=True),
    play_env_cfg=tripod_walk_imitate_flat_env_cfg(play=True, v2=True, v4=True, v5=True, straight=True),
    rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.4),
    runner_cls=VelocityOnPolicyRunner,
  )
  # r38s/r39s: V4 + tail twist penalty
  register_mjlab_task(
    task_id="Mjlab-Imitate-Walk-V4-Tail-Flat-Tripod",
    env_cfg=tripod_walk_imitate_flat_env_cfg(v2=True, v4=True, tail=True),
    play_env_cfg=tripod_walk_imitate_flat_env_cfg(play=True, v2=True, v4=True, tail=True),
    rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.4),
    runner_cls=VelocityOnPolicyRunner,
  )
  # r41: V5 on uneven ground (fine-tuned from r39)
  register_mjlab_task(
    task_id="Mjlab-Imitate-Walk-V5-Rough-Tripod",
    env_cfg=tripod_walk_imitate_flat_env_cfg(v2=True, v4=True, v5=True, rough=True),
    play_env_cfg=tripod_walk_imitate_flat_env_cfg(play=True, v2=True, v4=True, v5=True, rough=True),
    rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.4),
    runner_cls=VelocityOnPolicyRunner,
  )
  # r40: V4 with the looped cycle straightened (no sideways travel per loop)
  register_mjlab_task(
    task_id="Mjlab-Imitate-Walk-V5-Flat-Tripod",
    env_cfg=tripod_walk_imitate_flat_env_cfg(v2=True, v4=True, v5=True),
    play_env_cfg=tripod_walk_imitate_flat_env_cfg(play=True, v2=True, v4=True, v5=True),
    rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.4),
    runner_cls=VelocityOnPolicyRunner,
  )
  # r38/r39: V2 + looping cycle, spawn-frame targets, tail lift x2, knee penalty, real-robot obs
  register_mjlab_task(
    task_id="Mjlab-Imitate-Walk-V4-Flat-Tripod",
    env_cfg=tripod_walk_imitate_flat_env_cfg(v2=True, v4=True),
    play_env_cfg=tripod_walk_imitate_flat_env_cfg(play=True, v2=True, v4=True),
    rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.4),
    runner_cls=VelocityOnPolicyRunner,
  )
  # r37: V2 + spawn on the reference start pose (r35/r36 spawned at random yaw/xy)
  register_mjlab_task(
    task_id="Mjlab-Imitate-Walk-V3-Flat-Tripod",
    env_cfg=tripod_walk_imitate_flat_env_cfg(v2=True, v3=True),
    play_env_cfg=tripod_walk_imitate_flat_env_cfg(play=True, v2=True, v3=True),
    rl_cfg=tripod_ppo_runner_cfg(entropy_coef=0.02, init_std=0.4),
    runner_cls=VelocityOnPolicyRunner,
  )
