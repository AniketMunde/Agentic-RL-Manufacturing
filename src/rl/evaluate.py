"""Evaluation script for trained PPO agents and rule-based baseline.

This script evaluates a trained reinforcement learning agent and a
rule-based baseline on the manufacturing environment. It computes
episode-level results, aggregates metrics, saves CSV files, and
generates comparison plots.

Usage
-----
Run this script from the project root:

```
python -m src.rl.evaluate --config config.yaml --model models/ppo_manufacturing --episodes 50
```

CSV files will be saved under ``results/`` and comparison plots under
``results/``.
"""

from __future__ import annotations

import argparse
import csv
import os
import yaml
from typing import Any, Dict, List

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from ..env import ManufacturingEnv
from ..utils.metrics import compute_metrics
from ..utils.visualization import plot_comparison
from .rule_based import RuleBasedAgent


def build_env(config: Dict[str, Any]) -> ManufacturingEnv:
    env_kwargs = {
        "grid_size": config["env"]["grid_size"],
        "num_obstacles": config["env"]["num_obstacles"],
        "num_tasks": config["env"]["num_tasks"],
        "max_steps": config["env"]["max_steps"],
        "dynamic_block_prob": config["env"]["dynamic_block_prob"],
    }
    return ManufacturingEnv(**env_kwargs)


def evaluate_rl_agent(env: ManufacturingEnv, model_path: str, episodes: int) -> List[Dict[str, float]]:
    """Evaluate a trained RL agent on multiple episodes."""
    # Use non-vectorized environment for evaluation
    model = PPO.load(model_path)
    results = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        total_reward = 0.0
        steps = 0
        collisions = 0
        tasks_completed = 0
        total_tasks = len(env.tasks)
        while not done and not truncated:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(int(action))
            total_reward += reward
            steps += 1
            if info.get("collision", False):
                collisions += 1
            tasks_completed = total_tasks - info.get("tasks_remaining", 0)
        success = tasks_completed == total_tasks
        results.append(
            {
                "reward": total_reward,
                "steps": steps,
                "collisions": collisions,
                "tasks_completed": tasks_completed,
                "total_tasks": total_tasks,
                "success": success,
            }
        )
    return results


def evaluate_baseline(env: ManufacturingEnv, episodes: int) -> List[Dict[str, float]]:
    """Evaluate the rule-based baseline agent on multiple episodes."""
    agent = RuleBasedAgent(env)
    results = []
    for _ in range(episodes):
        episode_metrics = agent.run_episode(render=False)
        results.append(episode_metrics)
    return results


def save_results_csv(results: List[Dict[str, float]], filepath: str) -> None:
    """Save episode-level results to a CSV file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if not results:
        return
    fieldnames = list(results[0].keys())
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def main(config_path: str, model_path: str, episodes: int) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    # For evaluation, use single environment instance (no vectorization)
    env = build_env(config)

    # Evaluate RL agent
    rl_results = evaluate_rl_agent(env, model_path, episodes)
    rl_metrics = compute_metrics(rl_results)

    # Evaluate baseline
    baseline_results = evaluate_baseline(env, episodes)
    baseline_metrics = compute_metrics(baseline_results)

    # Save results
    save_results_csv(rl_results, os.path.join("results", "metrics_rl.csv"))
    save_results_csv(baseline_results, os.path.join("results", "metrics_baseline.csv"))
    # Save aggregated metrics for both agents
    with open(os.path.join("results", "comparison.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["agent", "success_rate", "avg_reward", "avg_steps", "avg_collisions", "task_completion_rate"],
        )
        writer.writeheader()
        writer.writerow({"agent": "ppo", **rl_metrics})
        writer.writerow({"agent": "baseline", **baseline_metrics})

    # Plot comparison bar chart
    plot_path = os.path.join("results", "agent_comparison.png")
    plot_comparison(rl_metrics, baseline_metrics, plot_path)
    print(f"Evaluation complete. Results saved to 'results' directory.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RL agent and baseline")
    parser.add_argument("--config", default="config.yaml", help="Path to configuration YAML")
    parser.add_argument("--model", default="models/ppo_manufacturing", help="Path to trained model")
    parser.add_argument("--episodes", type=int, default=20, help="Number of evaluation episodes")
    args = parser.parse_args()
    main(args.config, args.model, args.episodes)