"""Tests for reinforcement learning components."""

from __future__ import annotations

import os
import sys

# Add project root to Python path so that 'src' can be imported
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.env.manufacturing_env import ManufacturingEnv
from src.rl.rule_based import RuleBasedAgent


def test_rule_based_agent_runs_episode() -> None:
    env = ManufacturingEnv(grid_size=4, num_obstacles=1, num_tasks=1, max_steps=50, dynamic_block_prob=0.0)
    agent = RuleBasedAgent(env)
    result = agent.run_episode(render=False)
    # Ensure required keys are present
    assert "reward" in result
    assert "steps" in result
    assert "collisions" in result
    assert "tasks_completed" in result
    assert "success" in result
    # All metrics should be numeric or boolean
    assert isinstance(result["reward"], (float, int))
    assert isinstance(result["steps"], int)
    assert isinstance(result["collisions"], int)
    assert isinstance(result["tasks_completed"], int)
    assert isinstance(result["success"], bool)