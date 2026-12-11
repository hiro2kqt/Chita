"""PPO settings (from mjlab's Go1 velocity task, smaller network)."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def tripod_ppo_runner_cfg(entropy_coef: float = 0.01, init_std: float = 0.8) -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(256, 128, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={"class_name": "GaussianDistribution", "init_std": init_std, "std_type": "scalar"},
    ),
    critic=RslRlModelCfg(hidden_dims=(256, 128, 128), activation="elu", obs_normalization=True),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=entropy_coef,  # crawl 0.01: 0.02 (v2-v3) let action std climb to 0.83, jittery legs
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="tripod_crawl",
    logger="tensorboard",  # mjlab defaults to wandb (needs an account)
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=3_000,
  )
