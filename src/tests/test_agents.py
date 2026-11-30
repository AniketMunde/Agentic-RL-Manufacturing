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


def test_planner_parses_command(service) -> None:
    planner = PlannerAgent(use_llm=False, registry=service.registry)
    command = "Move item X from storage to assembly"
    plan = planner.plan(command)
    assert len(plan.tasks) == 1
    assert plan.tasks[0].item == 'X'
    assert plan.tasks[0].pickup == (0, 1) and plan.tasks[0].dropoff == (0, 2)


def test_executor_returns_metrics(scenario) -> None:
    env = ManufacturingEnv(scenario=scenario)
    executor = ExecutorAgent(env=env, model=None, use_rl=False)
    result = executor.run(tasks=None, max_steps=50)
    # Ensure basic metrics exist
    assert "reward" in result and "steps" in result and "success" in result
    assert result['success'] and result['steps'] == 2 and result['mission_id'] == scenario.mission_id


def test_evaluator_computes_metrics() -> None:
    evaluator = EvaluatorAgent()
    episode_results = [
        {"reward": 10.0, "steps": 5, "success": True, "collisions": 0, "tasks_completed": 1, "total_tasks": 1},
        {"reward": 5.0, "steps": 7, "success": False, "collisions": 1, "tasks_completed": 0, "total_tasks": 1},
    ]
    metrics = evaluator.evaluate(episode_results)
    assert "success_rate" in metrics and "avg_reward" in metrics
    assert metrics == {'success_rate': .5, 'avg_reward': 7.5, 'avg_steps': 6., 'avg_collisions': .5, 'task_completion_rate': .5}


def test_orchestrator_runs_command(service) -> None:
    env = ManufacturingEnv(grid_size=3, num_obstacles=0, num_tasks=1, max_steps=50, dynamic_block_prob=0.0)
    planner = PlannerAgent(use_llm=False, registry=service.registry)
    executor = ExecutorAgent(env=env, model=None, use_rl=False)
    evaluator = EvaluatorAgent()
    recovery = RecoveryAgent(env=env, planner=planner, executor=executor, evaluator=evaluator, max_retries=1)
    orchestrator = Orchestrator(env=env, planner=planner, executor=executor, evaluator=evaluator, recovery_agent=recovery)
    command = "Move item A from storage to assembly"
    outcome = orchestrator.run_command(command, max_steps=50, allow_recovery=True)
    assert "plan" in outcome and "episode_result" in outcome and "metrics" in outcome
    assert outcome['episode_result']['success']
    assert outcome['episode_result']['final_state']['tasks'][0]['dropoff'] == [0, 2]
