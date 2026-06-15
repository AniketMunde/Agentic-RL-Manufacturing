"""Rule-based baseline agent for the manufacturing environment.

This agent uses A* search to compute shortest paths for each task
sequentially. It serves as a baseline for comparing reinforcement
learning performance. If a path becomes blocked due to dynamic
obstacles, the agent replans. The agent does not learn; it simply
follows deterministic shortest paths at each step.
"""

from __future__ import annotations

from typing import Dict, Any

import numpy as np

from ..env import ManufacturingEnv, Task
from ..utils.path_planning import astar_path


class RuleBasedAgent:
    """Rule-based agent that uses path planning for task execution."""

    def __init__(self, env: ManufacturingEnv) -> None:
        self.env = env
        # Store current path for incremental action computation
        self.current_path: list[tuple[int, int]] = []

    def reset(self) -> None:
        """Reset internal state before running a new episode.

        This clears any stored path. It should be called whenever the
        environment is reset externally.
        """
        self.current_path = []

    def compute_action(self) -> int:
        """Compute the next action using path planning.

        This method examines the environment's current state and
        generates an action that moves the robot along a precomputed
        shortest path to the target (pickup or drop‑off). It does not
        advance the environment; the caller is responsible for calling
        ``env.step(action)`` afterwards.

        Returns
        -------
        int
            The action to take, encoded according to the environment's
            action space (0: up, 1: down, 2: left, 3: right, 4: stay).
        """
        env = self.env
        # If there is no current path or the next cell is blocked, recompute path
        if not self.current_path:
            current_task = env._get_current_task()
            if current_task is None:
                return 4  # no tasks remaining; stay
            # Choose target based on task status
            if current_task.status == "pending":
                target = current_task.pickup
            elif current_task.status == "picked":
                target = current_task.dropoff
            else:
                # Completed; move to next task by incrementing index
                env.current_task_index += 1
                return 4
            # Compute shortest path using A*
            path = astar_path(
                env.grid_size,
                env.robot_pos,
                target,
                set(env.obstacles),
                env.dynamic_blocks,
            )
            if path is None:
                # No path; stay in place
                return 4
            self.current_path = path
        # Next cell along the path
        next_pos = self.current_path.pop(0)
        rx, ry = env.robot_pos
        nx, ny = next_pos
        if nx < rx:
            return 0  # up
        if nx > rx:
            return 1  # down
        if ny < ry:
            return 2  # left
        if ny > ry:
            return 3  # right
        return 4

    def run_episode(self, render: bool = False) -> Dict[str, Any]:
        """Run one full rule-based baseline episode."""
        obs, _ = self.env.reset()

        done = False
        total_reward = 0.0
        steps = 0
        collisions = 0
        tasks_completed = 0
        total_tasks = len(self.env.tasks)

        current_path: list[tuple[int, int]] = []

        while not done:
            if render:
                self.env.render()

            if not current_path:
                current_task = self.env._get_current_task()

                if current_task is None:
                    break

                if current_task.status == "pending":
                    target = current_task.pickup
                elif current_task.status == "picked":
                    target = current_task.dropoff
                else:
                    self.env.current_task_index += 1
                    continue

                path = astar_path(
                    self.env.grid_size,
                    self.env.robot_pos,
                    target,
                    set(self.env.obstacles),
                    self.env.dynamic_blocks,
                )

                # If no path or already at target, stay for one step and let env process pickup/dropoff.
                if path is None or len(path) == 0:
                    action = 4
                else:
                    current_path = path
                    next_pos = current_path.pop(0)

                    rx, ry = self.env.robot_pos
                    nx, ny = next_pos

                    if nx < rx:
                        action = 0
                    elif nx > rx:
                        action = 1
                    elif ny < ry:
                        action = 2
                    elif ny > ry:
                        action = 3
                    else:
                        action = 4
            else:
                next_pos = current_path.pop(0)

                rx, ry = self.env.robot_pos
                nx, ny = next_pos

                if nx < rx:
                    action = 0
                elif nx > rx:
                    action = 1
                elif ny < ry:
                    action = 2
                elif ny > ry:
                    action = 3
                else:
                    action = 4

            obs, reward, terminated, truncated, info = self.env.step(action)

            total_reward += float(reward)
            steps += 1
            done = bool(terminated or truncated)

            if info.get("collision", False):
                collisions += 1
                current_path = []

            tasks_remaining = info.get("tasks_remaining", total_tasks - tasks_completed)
            tasks_completed = total_tasks - int(tasks_remaining)

            if current_path:
                next_target = current_path[0]
                if next_target in self.env.obstacles or next_target in self.env.dynamic_blocks:
                    current_path = []

        success = tasks_completed == total_tasks

        return {
            "reward": total_reward,
            "steps": steps,
            "collisions": collisions,
            "tasks_completed": tasks_completed,
            "total_tasks": total_tasks,
            "success": success,
        }