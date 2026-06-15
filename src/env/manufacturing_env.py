"""Custom Gymnasium environment for a smart manufacturing grid world.

This environment simulates a 2D manufacturing floor represented as a
grid. A robot must perform pick-and-drop tasks while avoiding static
obstacles and dynamically blocked cells. The environment provides rich
observation channels indicating the locations of obstacles, task
pick-up points, drop-off points, and the robot itself.

Key features:
 - Randomized start position and obstacle placement at each reset.
 - Support for multiple tasks with priority levels.
 - Dynamic blocked cells that can appear/disappear over time.
 - Reward shaping based on task completion, path efficiency,
   collision avoidance, and time penalties.

The observation space is a 3D tensor of shape
``(grid_size, grid_size, 4)`` where the channels correspond to:

```
  channel 0: static obstacles (1 if obstacle, else 0)
  channel 1: pick-up locations for pending tasks
  channel 2: drop-off locations for the current task
  channel 3: robot position
```

The action space is ``Discrete(5)`` representing the following actions:

0 → move up
1 → move down
2 → move left
3 → move right
4 → stay in place

The environment returns a reward and additional information at each step.

"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import gymnasium as gym
from gymnasium import spaces


@dataclass
class Task:
    """Represents a single pick-and-drop task.

    Attributes
    ----------
    pickup : Tuple[int, int]
        Grid coordinates of the item to pick up.
    dropoff : Tuple[int, int]
        Grid coordinates of the item's destination.
    priority : int
        Priority of the task. Larger numbers denote higher priority.
    status : str
        Current status of the task; one of ``"pending"``, ``"picked"``
        or ``"completed"``.
    """

    pickup: Tuple[int, int]
    dropoff: Tuple[int, int]
    priority: int
    status: str = field(default="pending")


class ManufacturingEnv(gym.Env):
    """Smart manufacturing reinforcement learning environment.

    Parameters
    ----------
    grid_size : int
        Size of the square grid world (N x N).
    num_obstacles : int
        Number of static obstacles to place in the grid at reset.
    num_tasks : int
        Number of pick-and-drop tasks per episode.
    max_steps : int
        Maximum number of steps per episode before termination.
    dynamic_block_prob : float
        Probability that a free cell becomes temporarily blocked at each step.
    seed : Optional[int]
        Random seed for reproducibility.
    """

    metadata = {"render_modes": ["console"], "render_fps": 4}

    def __init__(
        self,
        grid_size: int = 10,
        num_obstacles: int = 10,
        num_tasks: int = 3,
        max_steps: int = 200,
        dynamic_block_prob: float = 0.02,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.num_obstacles = num_obstacles
        self.num_tasks = num_tasks
        self.max_steps = max_steps
        self.dynamic_block_prob = dynamic_block_prob
        self._rng = random.Random(seed)

        # Define action and observation space
        # Actions: 0=Up, 1=Down, 2=Left, 3=Right, 4=Stay
        self.action_space = spaces.Discrete(5)

        # Observation: multi-channel binary grid
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.grid_size, self.grid_size, 4),
            dtype=np.float32,
        )

        # Initialize state variables
        self.obstacles: List[Tuple[int, int]] = []
        self.dynamic_blocks: Dict[Tuple[int, int], int] = {}
        self.tasks: List[Task] = []
        self.robot_pos: Tuple[int, int] = (0, 0)
        self.current_task_index: int = 0
        self.step_count: int = 0

    def _generate_obstacles(self) -> List[Tuple[int, int]]:
        """Randomly generate obstacle coordinates avoiding robot and tasks."""
        obstacles = set()
        while len(obstacles) < self.num_obstacles:
            x = self._rng.randrange(self.grid_size)
            y = self._rng.randrange(self.grid_size)
            # Avoid placing obstacles on current robot or task positions
            if (x, y) == self.robot_pos:
                continue
            # Avoid tasks positions (we don't know tasks yet but we can filter later)
            obstacles.add((x, y))
        return list(obstacles)

    def _generate_tasks(self) -> List[Task]:
        """Generate a list of tasks with random pickup/dropoff and priorities."""
        tasks: List[Task] = []
        for _ in range(self.num_tasks):
            # ensure pickup and dropoff are not obstacles or equal
            while True:
                pickup = (
                    self._rng.randrange(self.grid_size),
                    self._rng.randrange(self.grid_size),
                )
                dropoff = (
                    self._rng.randrange(self.grid_size),
                    self._rng.randrange(self.grid_size),
                )
                if pickup != dropoff and pickup not in self.obstacles and dropoff not in self.obstacles:
                    break
            priority = self._rng.randint(1, 3)
            tasks.append(Task(pickup, dropoff, priority))
        # Sort tasks by priority descending (higher priority first)
        tasks.sort(key=lambda t: t.priority, reverse=True)
        return tasks

    def _update_dynamic_blocks(self) -> None:
        """Update dynamic blocked cells, adding and removing as time progresses."""
        # Decrease lifetime and remove expired dynamic blocks
        to_remove = [pos for pos, lifetime in self.dynamic_blocks.items() if lifetime <= 0]
        for pos in to_remove:
            del self.dynamic_blocks[pos]
        # Randomly add new dynamic block with given probability
        if self._rng.random() < self.dynamic_block_prob:
            # Choose a free cell (not obstacle, not robot, not tasks)
            empty_cells = [
                (x, y)
                for x in range(self.grid_size)
                for y in range(self.grid_size)
                if (
                    (x, y) not in self.obstacles
                    and (x, y) != self.robot_pos
                    and all(task.pickup != (x, y) for task in self.tasks if task.status == "pending")
                    and (x, y) not in self.dynamic_blocks
                )
            ]
            if empty_cells:
                pos = self._rng.choice(empty_cells)
                # dynamic block lifetime between 3 and 6 steps
                self.dynamic_blocks[pos] = self._rng.randint(3, 6)
        # Decrease lifetime for existing blocks
        for pos in list(self.dynamic_blocks.keys()):
            self.dynamic_blocks[pos] -= 1

    def _get_current_task(self) -> Optional[Task]:
        """Return the current task being executed or None if none left."""
        if self.current_task_index < len(self.tasks):
            return self.tasks[self.current_task_index]
        return None

    def _move_robot(self, action: int) -> Tuple[Tuple[int, int], bool]:
        """Compute the robot's next position based on the action.

        Returns a tuple ``(new_pos, collision)`` where ``collision`` is True
        if the robot attempted to move into an obstacle or dynamic block.
        """
        x, y = self.robot_pos
        if action == 0:  # up
            new_pos = (x - 1, y)
        elif action == 1:  # down
            new_pos = (x + 1, y)
        elif action == 2:  # left
            new_pos = (x, y - 1)
        elif action == 3:  # right
            new_pos = (x, y + 1)
        else:  # stay
            new_pos = (x, y)
        # Check bounds
        new_x, new_y = new_pos
        if not (0 <= new_x < self.grid_size and 0 <= new_y < self.grid_size):
            return self.robot_pos, True
        # Check obstacles and dynamic blocks
        if new_pos in self.obstacles or new_pos in self.dynamic_blocks:
            return self.robot_pos, True
        return new_pos, False

    def _compute_observation(self) -> np.ndarray:
        """Generate the observation tensor from the current state."""
        obs = np.zeros((self.grid_size, self.grid_size, 4), dtype=np.float32)
        # Channel 0: static + dynamic obstacles
        for (x, y) in self.obstacles:
            obs[x, y, 0] = 1.0
        for (x, y) in self.dynamic_blocks.keys():
            obs[x, y, 0] = 1.0
        # Channel 1: pickup locations for pending tasks
        for task in self.tasks:
            if task.status == "pending":
                px, py = task.pickup
                obs[px, py, 1] = 1.0
        # Channel 2: dropoff location for current picked task
        current_task = self._get_current_task()
        if current_task and current_task.status == "picked":
            dx, dy = current_task.dropoff
            obs[dx, dy, 2] = 1.0
        # Channel 3: robot position
        rx, ry = self.robot_pos
        obs[rx, ry, 3] = 1.0
        return obs

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment to start a new episode.

        Returns
        -------
        observation : np.ndarray
            Initial observation tensor.
        info : dict
            Additional information about the reset, including the list of tasks.
        """
        super().reset(seed=seed)
        if seed is not None:
            self._rng.seed(seed)

        # Reset counters
        self.step_count = 0
        self.current_task_index = 0
        self.dynamic_blocks.clear()

        # Place robot at random free location
        self.robot_pos = (
            self._rng.randrange(self.grid_size),
            self._rng.randrange(self.grid_size),
        )

        # Generate obstacles
        self.obstacles = self._generate_obstacles()

        # Generate tasks (after obstacles so we avoid collisions)
        self.tasks = self._generate_tasks()

        # Ensure robot is not on an obstacle or task
        while (
            self.robot_pos in self.obstacles
            or any(task.pickup == self.robot_pos or task.dropoff == self.robot_pos for task in self.tasks)
        ):
            self.robot_pos = (
                self._rng.randrange(self.grid_size),
                self._rng.randrange(self.grid_size),
            )

        observation = self._compute_observation()
        info = {"tasks": [task.__dict__.copy() for task in self.tasks]}
        return observation, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Perform one step in the environment.

        Parameters
        ----------
        action : int
            Discrete action index.

        Returns
        -------
        observation : np.ndarray
            The observation tensor after performing the action.
        reward : float
            Reward obtained from this step.
        terminated : bool
            Whether the episode has terminated (all tasks completed).
        truncated : bool
            Whether the episode was truncated (e.g. max steps reached).
        info : dict
            Additional diagnostic information.
        """
        assert self.action_space.contains(action), f"Invalid action: {action}"

        self.step_count += 1
        reward = 0.0
        collision = False
        info: Dict[str, Any] = {}

        # Update dynamic blocks first
        self._update_dynamic_blocks()

        # Move the robot
        new_pos, collision = self._move_robot(action)
        if collision:
            # Collision penalty
            reward -= 5.0
        else:
            self.robot_pos = new_pos

        # Time penalty for each step
        reward -= 0.1

        # Interact with current task if any
        current_task = self._get_current_task()
        if current_task:
            if current_task.status == "pending" and self.robot_pos == current_task.pickup:
                current_task.status = "picked"
                reward += 1.0  # small reward for picking
            elif current_task.status == "picked" and self.robot_pos == current_task.dropoff:
                current_task.status = "completed"
                reward += 10.0  # reward for successful delivery
                self.current_task_index += 1

        # Check termination conditions
        terminated = self.current_task_index >= len(self.tasks)
        truncated = self.step_count >= self.max_steps and not terminated

        observation = self._compute_observation()

        # Metrics for info
        info.update(
            {
                "step_count": self.step_count,
                "collision": collision,
                "tasks_remaining": len(self.tasks) - self.current_task_index,
            }
        )

        return observation, float(reward), terminated, truncated, info

    def render(self, mode: str = "console") -> None:
        """Render the current environment state.

        Parameters
        ----------
        mode : str
            Rendering mode. Only ``"console"`` is supported.
        """
        if mode != "console":
            raise NotImplementedError("Only console render mode is supported.")
        grid = np.full((self.grid_size, self.grid_size), fill_value='.')
        # Obstacles
        for (x, y) in self.obstacles:
            grid[x, y] = '#'
        # Dynamic blocks
        for (x, y) in self.dynamic_blocks.keys():
            grid[x, y] = 'X'
        # Pending pickups
        for task in self.tasks:
            if task.status == "pending":
                px, py = task.pickup
                grid[px, py] = 'P'
        # Current dropoff if picked
        current_task = self._get_current_task()
        if current_task and current_task.status == "picked":
            dx, dy = current_task.dropoff
            grid[dx, dy] = 'D'
        # Robot
        rx, ry = self.robot_pos
        grid[rx, ry] = 'R'
        # Print grid
        print("\n".join("".join(row) for row in grid))

    def close(self) -> None:
        """Clean up resources (no-op for this environment)."""
        pass