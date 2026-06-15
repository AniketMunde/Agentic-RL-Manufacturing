"""Evaluator agent for computing episode metrics.

This agent aggregates raw episode results into high‑level performance
metrics. It acts as a simple wrapper around the utility functions
provided in ``src/utils/metrics.py`` and can be extended to include
additional evaluation criteria in the future.
"""

from __future__ import annotations

from typing import List, Dict, Any

from ..utils.metrics import compute_metrics


class EvaluatorAgent:
    """Aggregates episode results into summary statistics."""

    def __init__(self) -> None:
        pass

    def evaluate(self, episode_results: List[Dict[str, Any]]) -> Dict[str, float]:
        """Compute aggregated metrics from a list of episode results.

        Each element of ``episode_results`` should be a dictionary with
        keys ``reward``, ``steps``, ``success``, ``collisions`` and
        ``tasks_completed``. These keys are produced by the
        ``ExecutorAgent.run`` method.

        Parameters
        ----------
        episode_results : list of dict
            Raw metrics for individual episodes.

        Returns
        -------
        dict
            Aggregated metrics including success rate, average reward,
            average steps, average collisions and task completion rate.
        """
        if not episode_results:
            return {
                "success_rate": 0.0,
                "avg_reward": 0.0,
                "avg_steps": 0.0,
                "avg_collisions": 0.0,
                "task_completion_rate": 0.0,
            }
        # Use compute_metrics from utils directly on the raw results
        metrics = compute_metrics(episode_results)
        return metrics