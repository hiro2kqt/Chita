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
  rl_cfg=tripod_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
