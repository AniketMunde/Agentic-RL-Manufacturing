"""Tests for planner, executor, evaluator and orchestrator agents."""

from __future__ import annotations

import os
import sys

# Add project root to Python path so that 'src' can be imported
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.env.manufacturing_env import ManufacturingEnv
from src.agents import (
    PlannerAgent,
    ExecutorAgent,
    EvaluatorAgent,
    RecoveryAgent,
    Orchestrator,
)


def test_planner_parses_command() -> None:
    planner = PlannerAgent(use_llm=False)
    command = "Move item X from storage to assembly"
    plan = planner.plan(command)
    assert isinstance(plan, list)
    if plan:
        task = plan[0]
        assert "item" in task and "source" in task and "destination" in task and "priority" in task


def test_executor_returns_metrics() -> None:
    env = ManufacturingEnv(grid_size=4, num_obstacles=1, num_tasks=1, max_steps=50, dynamic_block_prob=0.0)
    executor = ExecutorAgent(env=env, model=None, use_rl=False)
    result = executor.run(tasks=None, max_steps=50)
    # Ensure basic metrics exist
    assert "reward" in result and "steps" in result and "success" in result


def test_evaluator_computes_metrics() -> None:
    evaluator = EvaluatorAgent()
    episode_results = [
        {"reward": 10.0, "steps": 5, "success": True, "collisions": 0, "tasks_completed": 1},
        {"reward": 5.0, "steps": 7, "success": False, "collisions": 1, "tasks_completed": 0},
    ]
    metrics = evaluator.evaluate(episode_results)
    assert "success_rate" in metrics and "avg_reward" in metrics


def test_orchestrator_runs_command() -> None:
    env = ManufacturingEnv(grid_size=4, num_obstacles=1, num_tasks=1, max_steps=50, dynamic_block_prob=0.0)
    planner = PlannerAgent(use_llm=False)
    executor = ExecutorAgent(env=env, model=None, use_rl=False)
    evaluator = EvaluatorAgent()
    recovery = RecoveryAgent(env=env, planner=planner, executor=executor, evaluator=evaluator, max_retries=1)
    orchestrator = Orchestrator(env=env, planner=planner, executor=executor, evaluator=evaluator, recovery_agent=recovery)
    command = "Move item A from storage to assembly"
    outcome = orchestrator.run_command(command, max_steps=50, allow_recovery=True)
    assert "plan" in outcome and "episode_result" in outcome and "metrics" in outcome