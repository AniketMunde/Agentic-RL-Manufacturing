"""Explicit missions and serialized policy-independent event schedules."""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
from .domain import Coordinate, DynamicEvent, Scenario, ScenarioRole, Task, TaskPlan, coordinate, integer

DEFAULT_LOCATIONS = {'Storage A': (1,1), 'Assembly B': (8,8), 'Inspection C': (1,8), 'Warehouse D': (8,1),
                     'storage': (1,1), 'assembly': (8,8), 'assembly station': (8,8),
                     'inspection': (1,8), 'warehouse': (8,1), 'delivery': (1,8)}


class LocationRegistry:
    def __init__(self, locations: dict[str, Coordinate]) -> None:
        if not isinstance(locations, dict) or not locations:
            raise ValueError('A location registry must be a nonempty mapping')
        self._locations = {}
        for name, value in locations.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError('Location names must be nonempty')
            key = ' '.join(name.casefold().split())
            if key in self._locations:
                raise ValueError('Duplicate normalized location')
            self._locations[key] = coordinate(value, name)

    def resolve(self, name: str) -> Coordinate:
        key = ' '.join(name.casefold().strip().split())
        if key not in self._locations:
            raise ValueError(f'Unknown manufacturing location: {name!r}')
        return self._locations[key]


def scenario_fingerprint(scenario: Scenario) -> str:
    return hashlib.sha256(json.dumps(scenario.to_dict(), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def generate_scenario(*, grid_shape=(10,10), num_obstacles=15, num_tasks=3, max_steps=200,
                      dynamic_block_prob=.02, seed=0, role=ScenarioRole.DEVELOPMENT,
                      plan: TaskPlan | None = None, initial_robot=None, observation_mode='full', scenario_id=None) -> Scenario:
    shape = coordinate(grid_shape, 'grid_shape')
    if min(shape) < 2: raise ValueError('Grid dimensions must be >= 2')
    integer(num_obstacles, 'num_obstacles'); integer(num_tasks, 'num_tasks', 1)
    integer(max_steps, 'max_steps', 1); integer(seed, 'seed')
    if isinstance(dynamic_block_prob, bool) or not isinstance(dynamic_block_prob, (int,float)) or not 0 <= dynamic_block_prob <= 1:
        raise ValueError('dynamic_block_prob must be finite and in [0,1]')
    cells = [(x,y) for x in range(shape[0]) for y in range(shape[1])]
    if num_obstacles > len(cells)-3: raise ValueError('Too many obstacles')
    rng = np.random.default_rng(seed)
    mission = plan.plan_id if plan else f'{ScenarioRole(role).value}-{seed}'
    if initial_robot is not None and coordinate(initial_robot) not in cells:
        raise ValueError('Initial robot outside grid')
    if plan and any(p not in cells for t in plan.tasks for p in (t.pickup,t.dropoff)):
        raise ValueError('Configured location outside grid')
    for _ in range(100):
        robot = coordinate(initial_robot) if initial_robot is not None else cells[int(rng.integers(len(cells)))]
        if plan:
            tasks = deepcopy(plan.tasks)
            forbidden = {robot, *(p for t in tasks for p in (t.pickup,t.dropoff))}
            candidates = [p for p in cells if p not in forbidden]
            if num_obstacles > len(candidates): raise ValueError('Obstacle count conflicts with mission endpoints')
            obstacles = tuple(candidates[int(i)] for i in rng.choice(len(candidates), num_obstacles, replace=False))
        else:
            candidates = [p for p in cells if p != robot]
            obstacles = tuple(candidates[int(i)] for i in rng.choice(len(candidates), num_obstacles, replace=False))
            free = [p for p in candidates if p not in obstacles]
            tasks = []
            for i in range(num_tasks):
                a,b = rng.choice(len(free),2,replace=False)
                tasks.append(Task(f'task-{i+1}',f'item-{i+1}',free[int(a)],free[int(b)],int(rng.integers(1,4))))
            tasks = tuple(sorted(tasks,key=lambda t:t.priority,reverse=True))
        try:
            base = Scenario(scenario_id or f'{mission}-seed-{seed}',shape,robot,obstacles,tuple(tasks),max_steps,seed,
                            observation_mode=observation_mode,role=role,mission_id=mission,
                            operating_mode='instruction' if plan else 'benchmark',command=plan.command if plan else None)
        except ValueError as exc:
            if 'unreachable' in str(exc): continue
            raise
        free = [p for p in cells if p not in obstacles]
        events = []
        for step in range(1,max_steps+1):
            if rng.random() < dynamic_block_prob:
                events.append(DynamicEvent(step,free[int(rng.integers(len(free)))],int(rng.integers(min(3,max_steps),min(6,max_steps)+1))))
        data = base.to_dict(); data['dynamic_events'] = [vars(e) for e in events]
        return Scenario.from_dict(data)
    raise ValueError('Could not sample a statically reachable layout in 100 attempts')


def save_scenario(scenario: Scenario, path: str | Path) -> None:
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream: json.dump(scenario.to_dict(),stream,indent=2)


def load_scenario(path: str | Path) -> Scenario:
    return Scenario.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))
