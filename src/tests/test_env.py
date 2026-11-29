"""Unit tests for the manufacturing environment."""

from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.env.manufacturing_env import ManufacturingEnv


def test_environment_reset_and_step() -> None:
    env = ManufacturingEnv(
        grid_size=5,
        num_obstacles=1,
        num_tasks=1,
        max_steps=50,
        dynamic_block_prob=0.0,
    )

    obs, info = env.reset()

    assert obs['grid'].shape == (5, 5, 8), "Observation v2 shape mismatch"
    assert env.observation_space.contains(obs)
    assert isinstance(info, dict)

    action = 4  # stay

    next_obs, reward, terminated, truncated, info = env.step(action)

    assert next_obs['grid'].shape == obs['grid'].shape
    assert reward == -0.1
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)
