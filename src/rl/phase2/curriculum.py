"""Separately versioned curriculum using the accepted v2 observation tensors."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
from ...domain import Scenario, ScenarioRole, Task, DynamicEvent, integer
from ...env import ManufacturingEnv
from ...scenarios import scenario_fingerprint

GENERATOR_VERSION = 'phase2_curriculum_v1'
ROLES = ('training', 'debugging', 'validation', 'final_id', 'distribution_shift')


@dataclass(frozen=True)
class Stage:
    number: int
    grid: int
    tasks: int
    horizon: int
    execution_budget: int
    threshold: float
    description: str


STAGES = {
    1: Stage(1, 4, 1, 40, 24, .98, 'Empty grid, initial item already carried, single active destination'),
    2: Stage(2, 4, 1, 40, 40, .95, 'Empty grid, one pickup followed by delivery'),
    3: Stage(3, 6, 1, 60, 60, .90, 'Reachable wall-and-gap layouts, no dynamics'),
    4: Stage(4, 6, 1, 80, 80, .85, 'Wall-and-gap layouts with exogenous temporary blocks'),
    5: Stage(5, 6, 3, 120, 120, .80, 'Three sequential tasks, priorities, exogenous blocks'),
}


def seed_for(stage, role, index):
    if stage not in STAGES or role not in ROLES:
        raise ValueError('Unknown curriculum stage or experiment role')
    integer(index, 'scenario index')
    if index >= 100_000:
        raise ValueError('Role seed namespace exhausted')
    return stage * 1_000_000 + (ROLES.index(role) + 1) * 100_000 + index


def geometry_key(scenario):
    """Ignores seed/identity; detects actual repeated geometry, mission and schedule."""
    data = {'grid': scenario.grid_shape, 'robot': scenario.initial_robot,
            'obstacles': sorted(scenario.static_obstacles),
            'tasks': [(t.pickup, t.dropoff, t.priority) for t in scenario.tasks],
            'events': [(e.step, e.cell, e.lifetime) for e in scenario.dynamic_events]}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def stage1_pairs(role):
    pairs = list(itertools.permutations(itertools.product(range(4), repeat=2), 2))
    order = np.random.default_rng(42000).permutation(len(pairs))
    bounds = {'training': (0, 100), 'validation': (100, 200),
              'debugging': (200, 216), 'final_id': (216, 240)}
    a, b = bounds[role]
    return [pairs[int(i)] for i in order[a:b]]


def make_scenario(stage, role, index):
    seed = seed_for(stage, role, index)
    spec = STAGES[stage]
    rng = np.random.default_rng(seed)
    grid = spec.grid + (1 if role == 'distribution_shift' else 0)
    cells = list(itertools.product(range(grid), repeat=2))
    obstacles = ()
    if stage >= 3:
        # Layout-family separation, not merely independent random seeds.
        if role == 'training':
            row = int(rng.integers(1, 3)); gap = int(rng.integers(grid))
            obstacles = tuple((row, c) for c in range(grid) if c != gap)
        elif role == 'validation':
            col = int(rng.integers(1, 3)); gap = int(rng.integers(grid))
            obstacles = tuple((r, col) for r in range(grid) if r != gap)
        elif role == 'final_id':
            gap = int(rng.integers(grid)); obstacles = tuple((4, c) for c in range(grid) if c != gap)
        else:
            gap = int(rng.integers(grid)); obstacles = tuple((r, 3) for r in range(grid) if r != gap)
    free = [p for p in cells if p not in obstacles]
    if stage == 1 and role != 'distribution_shift':
        pairs = stage1_pairs(role)
        robot, destination = pairs[index % len(pairs)]
        endpoints = [(robot, destination)]
    else:
        for _ in range(10_000):
            chosen = rng.choice(len(free), 3, replace=False)
            robot, pickup, dropoff = (free[int(k)] for k in chosen)
            if stage != 2 or role == 'distribution_shift':
                break
            bucket = int(hashlib.sha256(repr((robot, pickup, dropoff)).encode()).hexdigest(), 16) % 10
            allowed = {'training': set(range(6)), 'validation': {6, 7}, 'debugging': {8}, 'final_id': {9}}
            if bucket in allowed[role]:
                break
        else:
            raise RuntimeError('Could not generate a role-separated task')
        endpoints = [(robot if stage == 1 else pickup, dropoff)]
        for _ in range(spec.tasks - 1):
            a, b = rng.choice(len(free), 2, replace=False)
            endpoints.append((free[int(a)], free[int(b)]))
    tasks = tuple(Task(f'task-{k}', f'item-{k}', a, b, max(1, 3-k))
                  for k, (a, b) in enumerate(endpoints))
    events = []
    if stage >= 4:
        for step in range(1, spec.horizon + 1):
            if rng.random() < (.08 if stage == 4 else .05):
                events.append(DynamicEvent(step, free[int(rng.integers(len(free)))], int(rng.integers(3, 6))))
    scenario_role = (ScenarioRole.FINAL_TEST if role in {'final_id', 'distribution_shift'}
                     else ScenarioRole.DEVELOPMENT if role == 'debugging' else ScenarioRole(role))
    return Scenario(f'phase2-s{stage}-{role}-{seed}', (grid, grid), robot, obstacles, tasks,
                    spec.horizon, seed, tuple(events), 'full', scenario_role, operating_mode='benchmark')


def assert_development_role(scenario):
    if scenario.role == ScenarioRole.FINAL_TEST:
        raise PermissionError('Phase 2 forbids final-ID and distribution-shift evaluation')


class CurriculumEnv(ManufacturingEnv):
    """Only reset initialization/budget differs; base transition/reward code is retained."""
    def __init__(self, stage, *, stream_seed=0, fixed_scenario=None):
        if stage not in STAGES:
            raise ValueError('Unknown curriculum stage')
        self.stage = stage
        self.stream = np.random.default_rng(stream_seed)
        self.fixed = fixed_scenario
        example = fixed_scenario or make_scenario(stage, 'training', 0)
        super().__init__(scenario=example)
        self._fixed_scenario = None

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.stream = np.random.default_rng(seed)
        supplied = (options or {}).get('scenario')
        scenario = supplied or self.fixed or make_scenario(self.stage, 'training', int(self.stream.integers(100_000)))
        assert_development_role(scenario)
        obs, info = super().reset(options={'scenario': scenario})
        self.set_execution_budget(STAGES[self.stage].execution_budget)
        if self.stage == 1:
            # Explicit navigation-only curriculum: pickup is initially completed.
            self.tasks[0].status = 'picked'
        return self._compute_observation(), self._info(curriculum_stage=self.stage,
                                                       initial_carrying=self.stage == 1)

    def step(self, action):
        task = self._get_current_task()
        goal = task.dropoff if task.status == 'picked' else task.pickup
        before = sum(abs(a-b) for a,b in zip(self.robot_pos, goal))
        obs, reward, terminated, truncated, info = super().step(action)
        after = sum(abs(a-b) for a,b in zip(self.robot_pos, goal))
        info.update(goal_distance_before=before, goal_distance_after=after,
                    goal_distance_progress=before-after, robot_position=self.robot_pos,
                    task_completion_fraction=self.current_task_index/self.num_tasks,
                    pickup_event=bool(info['reward_components']['pickup']))
        return obs, reward, terminated, truncated, info


def potential(observation):
    """Negative remaining Manhattan mission length; only public v2 features are used."""
    grid = observation['grid']
    robot = np.argwhere(grid[:, :, 3] > .5)[0].astype(float)
    scale = np.array([grid.shape[0]-1, grid.shape[1]-1])
    distance = 0.
    for task in observation['tasks']:
        if task[7] > .5:
            continue
        pickup, dropoff = np.rint(task[:2] * scale), np.rint(task[2:4] * scale)
        if task[5] > .5:
            distance += np.abs(robot-pickup).sum()
            robot = pickup
        distance += np.abs(robot-dropoff).sum()
        robot = dropoff
    return -float(distance) / float(scale.sum())


def shaping_term(before, after, gamma, *, boundary=False):
    if not 0 <= gamma < 1:
        raise ValueError('Shaping gamma must be in [0,1)')
    return gamma * (0. if boundary else potential(after)) - potential(before)


class TrainingAdapter(gym.Wrapper):
    """Finite observed budget is an absorbing task boundary, not an artificial time limit."""
    def __init__(self, env, reward_variant='reward_v1', gamma=.99):
        super().__init__(env)
        if reward_variant not in {'reward_v1', 'potential_manhattan_v1'}:
            raise ValueError('Unknown reward variant')
        self.variant, self.gamma, self.previous = reward_variant, gamma, None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.previous = obs
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info, external_reward=reward, original_truncated=truncated)
        bonus = shaping_term(self.previous, obs, self.gamma, boundary=terminated or truncated) if self.variant != 'reward_v1' else 0.
        self.previous = obs
        info['shaping_reward'] = bonus
        # DummyVecEnv will set TimeLimit.truncated=False; no value bootstrap beyond a finite mission.
        return obs, reward + bonus, terminated or truncated, False, info


def create_bank(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    entries = []
    for stage in STAGES:
        for role, count in [('debugging', 16), ('validation', 100), ('final_id', 24), ('distribution_shift', 24)]:
            seen = set()
            index = 0
            while len(seen) < count:
                scenario = make_scenario(stage, role, index)
                index += 1
                key = geometry_key(scenario)
                if key in seen:
                    continue
                seen.add(key)
                path = f'stage{stage}/{role}/{scenario.seed}.json'
                target = root/path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(scenario.to_dict(), indent=2)+'\n', encoding='utf-8')
                entries.append({'stage':stage, 'role':role, 'seed':scenario.seed, 'path':path,
                                'sha256':scenario_fingerprint(scenario), 'geometry_key':key})
    # Geometry checks include unexecuted final definitions, never rollout results.
    for stage in STAGES:
        rows = [e for e in entries if e['stage'] == stage]
        keys = [e['geometry_key'] for e in rows]
        if len(set(keys)) != len(keys):
            raise ValueError('Cross-role duplicate geometry/mission/schedule')
    manifest = {'generator':GENERATOR_VERSION, 'frozen':True, 'entries':entries,
                'executed_final_scenarios':0, 'seed_namespaces':{str(s):{r:seed_for(s,r,0) for r in ROLES} for s in STAGES}}
    (root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    return manifest
