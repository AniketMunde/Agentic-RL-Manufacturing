"""Script to train a PPO agent on the manufacturing environment.

This script reads hyperparameters from ``config.yaml``, constructs
vectorized environments, trains a Proximal Policy Optimization (PPO)
agent using stable-baselines3, and saves the trained model and
training rewards. Optionally, a reward curve plot is generated.

Usage
-----
Run this script from the project root:

```
python -m src.rl.train --config config.yaml
```

The model will be saved to ``models/ppo_manufacturing`` and the
training rewards to ``results/training_rewards.npy``.
"""

from __future__ import annotations

import argparse
import os
import yaml
from typing import Any, Dict, List

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from ..env import ManufacturingEnv
from ..utils.visualization import plot_training_curve


class RewardTrackerCallback(BaseCallback):
    """Custom callback to record episode rewards during training."""

    def __init__(self) -> None:
        super().__init__()
        self.episode_rewards: List[float] = []
        self.current_reward: float = 0.0

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")

        if rewards is not None:
            self.current_reward += float(rewards[0])

        if dones is not None and bool(dones[0]):
            self.episode_rewards.append(self.current_reward)
            self.current_reward = 0.0

        return True


def build_envs(config: Dict[str, Any]) -> DummyVecEnv:
    """Create vectorized environments using the configuration."""
    env_kwargs = {
        "grid_size": config["env"]["grid_size"],
        "num_obstacles": config["env"]["num_obstacles"],
        "num_tasks": config["env"]["num_tasks"],
        "max_steps": config["env"]["max_steps"],
        "dynamic_block_prob": config["env"]["dynamic_block_prob"],
    }
    n_envs = config["rl"].get("n_envs", 1)

    def make_env() -> ManufacturingEnv:
        return ManufacturingEnv(**env_kwargs)

    return DummyVecEnv([make_env for _ in range(n_envs)])


def main(config_path: str) -> None:
    # Load configuration
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Build environments
    vec_env = build_envs(config)

    # Initialize PPO agent
    rl_config = config["rl"]
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=rl_config.get("learning_rate", 3e-4),
        gamma=rl_config.get("gamma", 0.99),
        gae_lambda=rl_config.get("gae_lambda", 0.95),
        verbose=1,
    )

    # Reward tracker callback
    reward_callback = RewardTrackerCallback()

    # Train the agent
    total_timesteps = rl_config.get("total_timesteps", 10000)
    model.learn(total_timesteps=total_timesteps, callback=reward_callback)

    # Save the trained model
    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "ppo_manufacturing")
    model.save(model_path)

    # Save episode rewards
    rewards = np.array(reward_callback.episode_rewards, dtype=float)
    os.makedirs("results", exist_ok=True)
    reward_file = os.path.join("results", "training_rewards.npy")
    np.save(reward_file, rewards)

    # Plot reward curve
    plot_path = os.path.join("results", "training_reward_curve.png")
    if len(rewards) > 0:
        plot_training_curve(rewards.tolist(), plot_path)
        print(f"Saved training reward curve to {plot_path}")
    else:
        print("No episode rewards recorded during training.")
    print(f"Training complete. Model saved to {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO agent on manufacturing environment")
    parser.add_argument(
        "--config", default="config.yaml", help="Path to configuration YAML file"
    )
    args = parser.parse_args()
    main(args.config)