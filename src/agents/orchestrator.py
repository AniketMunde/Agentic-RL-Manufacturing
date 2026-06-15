"""Orchestrator for coordinating planner, executor, evaluator and recovery agents.

This module defines a lightweight orchestrator that chains together
several agents to interpret a natural language command, execute the
resulting plan in the environment, evaluate performance and optionally
recover from failure. While LangGraph could be used for more complex
multi‑agent workflows, the current implementation provides a simple
sequential controller suitable for running in offline environments.
"""

from __future__ import annotations

from typing import Dict, Any, Optional, List

from ..env.manufacturing_env import ManufacturingEnv
from .planner_agent import PlannerAgent
from .executor_agent import ExecutorAgent
from .evaluator_agent import EvaluatorAgent
from .recovery_agent import RecoveryAgent


class Orchestrator:
    """Coordinates planning, execution and evaluation for a command."""

    def __init__(
        self,
        env: ManufacturingEnv,
        planner: PlannerAgent,
        executor: ExecutorAgent,
        evaluator: EvaluatorAgent,
        recovery_agent: Optional[RecoveryAgent] = None,
    ) -> None:
        self.env = env
        self.planner = planner
        self.executor = executor
        self.evaluator = evaluator
        self.recovery_agent = recovery_agent

    def run_command(
        self,
        command: str,
        max_steps: int = 500,
        allow_recovery: bool = True,
    ) -> Dict[str, Any]:
        """Execute a natural language command end‑to‑end.

        Parameters
        ----------
        command : str
            The instruction describing what the robot should do.
        max_steps : int, optional
            Maximum number of steps for the executor.
        allow_recovery : bool, optional
            Whether to invoke the recovery agent if the execution fails.

        Returns
        -------
        dict
            A dictionary containing the plan, raw episode result and
            aggregated metrics. If recovery is used, the result of
            recovery is also included.
        """
        plan = self.planner.plan(command)
        result = self.executor.run(tasks=plan, max_steps=max_steps)
        metrics = self.evaluator.evaluate([result])
        outcome: Dict[str, Any] = {
            "plan": plan,
            "episode_result": result,
            "metrics": metrics,
        }
        if not result.get("success", False) and allow_recovery and self.recovery_agent:
            recovery_result = self.recovery_agent.recover(command, max_steps=max_steps)
            outcome["recovery"] = recovery_result
        return outcome