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


def test_rule_based_agent_runs_episode(scenario) -> None:
    env = ManufacturingEnv(scenario=scenario)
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
    assert result['success'] and result['steps'] == 2 and result['tasks_completed'] == 1
    assert result['final_state']['tasks'][0]['task_id'] == 't1'
