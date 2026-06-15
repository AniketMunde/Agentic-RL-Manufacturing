"""Visualization utilities for training and evaluation.

This module contains helper functions for plotting training curves,
comparing agents, and converting grid states into images. The
visualizations leverage matplotlib for plotting and PIL for image
generation. These utilities are used by the evaluation script and the
Streamlit dashboard to present metrics and environment states.
"""

from __future__ import annotations

import os
from typing import List, Dict, Optional

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def plot_training_curve(rewards: List[float], output_path: str) -> None:
    """Plot the training reward curve and save to file.

    Parameters
    ----------
    rewards : list of float
        Reward obtained at each training episode.
    output_path : str
        Path to save the resulting plot.
    """
    plt.figure()
    plt.plot(rewards, label="Episode reward")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Training Reward Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    plt.close()


def plot_comparison(metrics_rl: Dict[str, float], metrics_baseline: Dict[str, float], output_path: str) -> None:
    """Plot a comparison bar chart between RL agent and baseline.

    Parameters
    ----------
    metrics_rl : dict
        Aggregated metrics for the reinforcement learning agent.
    metrics_baseline : dict
        Aggregated metrics for the rule-based baseline agent.
    output_path : str
        Path to save the resulting plot.
    """
    labels = ["Success Rate", "Avg Reward", "Avg Steps", "Avg Collisions", "Task Completion"]
    rl_values = [
        metrics_rl.get("success_rate", 0),
        metrics_rl.get("avg_reward", 0),
        metrics_rl.get("avg_steps", 0),
        metrics_rl.get("avg_collisions", 0),
        metrics_rl.get("task_completion_rate", 0),
    ]
    baseline_values = [
        metrics_baseline.get("success_rate", 0),
        metrics_baseline.get("avg_reward", 0),
        metrics_baseline.get("avg_steps", 0),
        metrics_baseline.get("avg_collisions", 0),
        metrics_baseline.get("task_completion_rate", 0),
    ]
    x = np.arange(len(labels))
    width = 0.35
    plt.figure()
    plt.bar(x - width / 2, rl_values, width, label="PPO Agent")
    plt.bar(x + width / 2, baseline_values, width, label="Rule-Based")
    plt.xticks(x, labels, rotation=45)
    plt.ylabel("Value")
    plt.title("Agent vs Baseline Comparison")
    plt.legend()
    plt.grid(axis="y")
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    plt.close()


def grid_to_image(
    observation: np.ndarray,
    scale: int = 30,
    colors: Optional[Dict[str, tuple]] = None,
) -> Image.Image:
    """Convert an observation tensor into a PIL image for visualization.

    Parameters
    ----------
    observation : np.ndarray
        Observation tensor of shape (N, N, 4) from the environment.
    scale : int
        Number of pixels per grid cell.
    colors : dict, optional
        Mapping of entity names to RGB tuples. Keys: ``"empty"``,
        ``"obstacle"``, ``"pickup"``, ``"dropoff"``, ``"robot"``.

    Returns
    -------
    PIL.Image
        RGB image representing the grid.
    """
    n, _, channels = observation.shape
    assert channels == 4, "Observation must have 4 channels"
    if colors is None:
        colors = {
            "empty": (255, 255, 255),  # white
            "obstacle": (0, 0, 0),     # black
            "pickup": (0, 255, 0),     # green
            "dropoff": (0, 0, 255),    # blue
            "robot": (255, 0, 0),      # red
        }
    # Create base image
    img = Image.new("RGB", (n * scale, n * scale), colors["empty"])
    pixels = img.load()
    for i in range(n):
        for j in range(n):
            # Determine entity for this cell based on channel ordering
            if observation[i, j, 3] == 1:
                color = colors["robot"]
            elif observation[i, j, 2] == 1:
                color = colors["dropoff"]
            elif observation[i, j, 1] == 1:
                color = colors["pickup"]
            elif observation[i, j, 0] == 1:
                color = colors["obstacle"]
            else:
                color = colors["empty"]
            # Fill cell with color
            for dx in range(scale):
                for dy in range(scale):
                    pixels[j * scale + dy, i * scale + dx] = color
    return img