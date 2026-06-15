"""Helper functions for computing evaluation metrics.

This module defines utility functions that aggregate metrics from
episodes into summary statistics such as success rate, average
rewards, average number of steps, collision count, and task
completion rate. It is used by evaluation scripts to produce
consistent metrics across different agents.
"""

from __future__ import annotations

from typing import List, Dict


def compute_metrics(results: List[Dict[str, float]]) -> Dict[str, float]:
    """Aggregate raw episode results into summary metrics.

    Parameters
    ----------
    results : list of dict
        Each element of the list corresponds to an episode and must
        contain at least the following keys: ``reward``, ``steps``,
        ``success`` (boolean), ``collisions``, ``tasks_completed`` and
        ``total_tasks``.

    Returns
    -------
    dict
        Aggregated metrics with keys ``success_rate``, ``avg_reward``,
        ``avg_steps``, ``avg_collisions`` and ``task_completion_rate``.
    """
    if not results:
        return {
            "success_rate": 0.0,
            "avg_reward": 0.0,
            "avg_steps": 0.0,
            "avg_collisions": 0.0,
            "task_completion_rate": 0.0,
        }
    num_episodes = len(results)
    successes = sum(1 for r in results if r.get("success", False))
    total_reward = sum(r.get("reward", 0.0) for r in results)
    total_steps = sum(r.get("steps", 0) for r in results)
    total_collisions = sum(r.get("collisions", 0) for r in results)
    completion_rates = [
        r.get("tasks_completed", 0) / max(1, r.get("total_tasks", 1)) for r in results
    ]

    return {
        "success_rate": successes / num_episodes,
        "avg_reward": total_reward / num_episodes,
        "avg_steps": total_steps / num_episodes,
        "avg_collisions": total_collisions / num_episodes,
        "task_completion_rate": sum(completion_rates) / num_episodes,
    }