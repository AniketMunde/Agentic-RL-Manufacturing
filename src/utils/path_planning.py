"""Utilities for path planning in grid worlds.

This module provides implementations of A* search to compute
shortest paths between two points in a grid while avoiding obstacles
and blocked cells. It is used by the rule-based baseline agent and
recovery agent for replanning when tasks fail.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Set
import heapq
from dataclasses import dataclass
from enum import Enum

Coordinate = Tuple[int, int]


class PathStatus(str, Enum):
    AT_GOAL = 'at_goal'
    ROUTE = 'route'
    TEMPORARILY_BLOCKED = 'temporarily_blocked'
    NO_ROUTE = 'no_route'
    INVALID_SCENARIO = 'invalid_scenario'


@dataclass(frozen=True)
class PathResult:
    status: PathStatus
    nodes: tuple[Coordinate, ...] = ()
    reason: str = ''


def find_path(grid_shape, start, goal, obstacles, dynamic_blocks) -> PathResult:
    """Structured contract around the retained A* algorithm; no ambiguous empty paths."""
    rows, cols = (grid_shape, grid_shape) if isinstance(grid_shape, int) else grid_shape
    points = [start, goal, *obstacles, *dynamic_blocks]
    if min(rows, cols) < 2 or any(len(p) != 2 or not (0 <= p[0] < rows and 0 <= p[1] < cols) for p in points):
        return PathResult(PathStatus.INVALID_SCENARIO, reason='coordinate outside grid')
    if start in obstacles or goal in obstacles:
        return PathResult(PathStatus.INVALID_SCENARIO, reason='endpoint in static obstacle')
    if start == goal:
        return PathResult(PathStatus.AT_GOAL)
    path = astar_path(grid_shape, start, goal, set(obstacles), dynamic_blocks)
    if path is not None:
        return PathResult(PathStatus.ROUTE, tuple(path))
    static_path = astar_path(grid_shape, start, goal, set(obstacles), set())
    if static_path is not None:
        return PathResult(PathStatus.TEMPORARILY_BLOCKED, reason='dynamic occupancy blocks a statically reachable goal')
    return PathResult(PathStatus.NO_ROUTE, reason='goal disconnected by static topology')


def astar_path(
    grid_size: int,
    start: Coordinate,
    goal: Coordinate,
    obstacles: Set[Coordinate],
    dynamic_blocks: Set[Coordinate] | Dict[Coordinate, int],
) -> Optional[List[Coordinate]]:
    """Compute a shortest path from ``start`` to ``goal`` using A* search.

    Parameters
    ----------
    grid_size : int
        Size of the grid (N x N).
    start : (int, int)
        Starting coordinate.
    goal : (int, int)
        Target coordinate.
    obstacles : set of (int, int)
        Set of static obstacle coordinates.
    dynamic_blocks : set or dict of (int, int)
        Coordinates representing currently blocked cells (dynamic blocks).

    Returns
    -------
    list of (int, int) or None
        Sequence of coordinates from ``start`` to ``goal`` excluding the start.
        Returns ``None`` if no path exists.
    """
    rows, cols = (grid_size, grid_size) if isinstance(grid_size, int) else grid_size
    # Combine static and dynamic obstacles into a single set
    if isinstance(dynamic_blocks, dict):
        blocked = set(dynamic_blocks.keys())
    else:
        blocked = set(dynamic_blocks)
    blocked = blocked.union(obstacles)

    def heuristic(a: Coordinate, b: Coordinate) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    # A* search
    open_set: List[Tuple[int, Coordinate]] = []
    heapq.heappush(open_set, (0 + heuristic(start, goal), start))
    came_from: Dict[Coordinate, Optional[Coordinate]] = {start: None}
    g_score: Dict[Coordinate, int] = {start: 0}

    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            # Reconstruct path
            path: List[Coordinate] = []
            while current != start:
                path.append(current)
                current = came_from[current]  # type: ignore
            path.reverse()
            return path
        for dx, dy in directions:
            nx, ny = current[0] + dx, current[1] + dy
            neighbor = (nx, ny)
            # Skip invalid cells
            if not (0 <= nx < rows and 0 <= ny < cols):
                continue
            if neighbor in blocked:
                continue
            tentative_g = g_score[current] + 1
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f_score, neighbor))
    return None
