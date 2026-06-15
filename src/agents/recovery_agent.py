"""Recovery agent for replanning upon failure.

When the execution of a plan fails—due to the environment being
unreachable, excessive collisions or other issues—the recovery agent
invokes the planner to generate an alternative plan and retries
execution. It coordinates with the executor to run the new plan.

The current implementation performs a simple retry of the same plan.
Future work could incorporate more sophisticated techniques such as
reconsidering priorities, exploring alternative routes or invoking
different agents.
"""

from __future__ import annotations

from typing import List, Dict, Any, Optional

from ..env.manufacturing_env import ManufacturingEnv
from .planner_agent import PlannerAgent
from .executor_agent import ExecutorAgent
from .evaluator_agent import EvaluatorAgent


class RecoveryAgent:
    """Handles replanning when execution fails."""

    def __init__(
        self,
        env: ManufacturingEnv,
        planner: PlannerAgent,
        executor: ExecutorAgent,
        evaluator: EvaluatorAgent,
        max_retries: int = 1,
    ) -> None:
        self.env = env
        self.planner = planner
        self.executor = executor
        self.evaluator = evaluator
        self.max_retries = max_retries

    def recover(self, command: str, max_steps: int = 500) -> Dict[str, Any]:
        """Attempt to recover from a failed execution.

        This method replans using the original natural language command
        and executes the new plan. It repeats this process up to
        ``max_retries`` times or until success is achieved.

        Parameters
        ----------
        command : str
            The original natural language instruction.
        max_steps : int, optional
            Maximum number of steps for each retry.

        Returns
        -------
        dict
            The result of the final execution attempt. Includes metrics
            and a boolean ``recovered`` indicating whether recovery
            succeeded.
        """
        for attempt in range(self.max_retries):
            tasks = self.planner.plan(command)
            result = self.executor.run(tasks=tasks, max_steps=max_steps)
            if result.get("success", False):
                # Execution succeeded after replanning
                return {**result, "recovered": True, "attempts": attempt + 1}
        # All retries exhausted
        return {**result, "recovered": False, "attempts": self.max_retries}