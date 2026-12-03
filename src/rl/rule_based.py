"""Observation-only A* controller; both interfaces use the canonical runner."""
from __future__ import annotations
import numpy as np
from ..domain import ControllerAction, ControllerMetadata
from ..utils.path_planning import PathResult, PathStatus, find_path


class RuleBasedAgent:
    name = 'astar'

    def __init__(self, env=None):
        self.env = env
        self.current_path = []
        self.last_path_result = PathResult(PathStatus.AT_GOAL)

    def reset(self):
        self.current_path = []
        self.last_path_result = PathResult(PathStatus.AT_GOAL)

    def act(self, observation):
        grid = observation['grid']
        robots = np.argwhere(grid[:, :, 3] > .5)
        goals = np.argwhere(grid[:, :, 6] > .5)
        if len(robots) != 1:
            raise ValueError('Observation must have exactly one robot')
        if len(goals) == 0:
            if observation['context'][7] > 0:
                raise ValueError('Nonterminal observation is missing its active goal')
            self.last_path_result = PathResult(PathStatus.AT_GOAL)
            return ControllerAction.STAY
        if len(goals) != 1:
            raise ValueError('Active navigation target must be unambiguous')
        start, goal = tuple(map(int, robots[0])), tuple(map(int, goals[0]))
        static = {tuple(map(int, p)) for p in np.argwhere(grid[:, :, 0] > .5)}
        dynamic = {tuple(map(int, p)) for p in np.argwhere(grid[:, :, 1] > .5)}
        if observation['context'][6] > .5:
            # Occupancy with zero remaining lifetime expires before the next action.
            dynamic = {p for p in dynamic if grid[p[0], p[1], 2] > 0}
            step = int(round(float(observation['context'][5]) * len(observation['schedule'])))
            if step < len(observation['schedule']) and observation['schedule'][step, 0] > .5:
                birth = observation['schedule'][step]
                dynamic.add((int(round(float(birth[1]) * (grid.shape[0]-1))),
                             int(round(float(birth[2]) * (grid.shape[1]-1)))))
        # Replan every action from the actual observation; never consume an unconfirmed cached waypoint.
        self.last_path_result = find_path(grid.shape[:2], start, goal, static, dynamic)
        self.current_path = list(self.last_path_result.nodes)
        if self.last_path_result.status == PathStatus.INVALID_SCENARIO:
            raise ValueError(self.last_path_result.reason)
        if self.last_path_result.status != PathStatus.ROUTE:
            return ControllerAction.STAY
        next_pos = self.last_path_result.nodes[0]
        delta = next_pos[0]-start[0], next_pos[1]-start[1]
        actions = {(-1,0):0, (1,0):1, (0,-1):2, (0,1):3}
        if delta not in actions:
            raise ValueError('A* returned a non-adjacent movement')
        return ControllerAction(actions[delta])

    def compute_action(self, observation=None):
        if observation is None:
            if self.env is None:
                raise ValueError('An observation or environment adapter is required')
            observation = self.env._compute_observation()
        return int(self.act(observation))

    def run_episode(self, render=False, *, scenario=None, on_step=None, max_steps=None):
        if self.env is None:
            raise ValueError('run_episode requires an environment')
        from ..execution import RolloutRunner
        from ..recovery import RecoveryPolicy
        metadata = ControllerMetadata('astar', 'astar', self.env.schema_version, {'replan_each_action': True})
        return RolloutRunner(self.env, self, metadata, RecoveryPolicy(), on_step=on_step,
                             render=render).run(scenario=scenario, max_steps=max_steps).to_dict()
