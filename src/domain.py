"""Validated research contracts. No simulator or ML dependency is required here."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum, IntEnum
import math
from typing import Any

Coordinate = tuple[int, int]
OBSERVATION_VERSION = 'manufacturing_observation_v2'
ACTION_VERSION = 'grid_actions_v1'
REWARD_VERSION = 'reward_v1'


def integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def nonempty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a nonempty string')
    return value


def coordinate(value: Any, name: str = 'coordinate') -> Coordinate:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'{name} must contain row and column')
    return (integer(value[0], name), integer(value[1], name))


def jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return jsonable(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


class ControllerAction(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    STAY = 4


class ScenarioRole(str, Enum):
    DEVELOPMENT = 'development'
    TRAINING = 'training'
    VALIDATION = 'validation'
    FINAL_TEST = 'final_test'


@dataclass
class Task:
    task_id: str
    item: str
    pickup: Coordinate
    dropoff: Coordinate
    priority: int = 1
    status: str = 'pending'

    def __post_init__(self) -> None:
        nonempty(self.task_id, 'task_id'); nonempty(self.item, 'item')
        self.pickup = coordinate(self.pickup, 'pickup')
        self.dropoff = coordinate(self.dropoff, 'dropoff')
        if self.pickup == self.dropoff:
            raise ValueError('Pickup and dropoff must differ')
        integer(self.priority, 'priority', 1)
        if self.priority > 3:
            raise ValueError('priority must be in 1..3')
        if self.status not in {'pending', 'picked', 'completed'}:
            raise ValueError('Unknown task status')


@dataclass(frozen=True)
class TaskPlan:
    plan_id: str
    command: str
    tasks: tuple[Task, ...]

    def __post_init__(self) -> None:
        nonempty(self.plan_id, 'plan_id'); nonempty(self.command, 'command')
        object.__setattr__(self, 'tasks', tuple(self.tasks))
        if not self.tasks or not all(isinstance(t, Task) for t in self.tasks):
            raise ValueError('A plan requires validated Task objects')
        if len({t.task_id for t in self.tasks}) != len(self.tasks):
            raise ValueError('Task IDs must be unique')
        if any(t.status != 'pending' for t in self.tasks):
            raise ValueError('New plans must contain pending tasks')

    def to_dict(self):
        return jsonable(self)

    @classmethod
    def from_dict(cls, data):
        return cls(data['plan_id'], data['command'], tuple(Task(**t) for t in data['tasks']))


@dataclass(frozen=True)
class DynamicEvent:
    step: int
    cell: Coordinate
    lifetime: int

    def __post_init__(self) -> None:
        integer(self.step, 'event step', 1); integer(self.lifetime, 'event lifetime', 1)
        object.__setattr__(self, 'cell', coordinate(self.cell, 'event cell'))


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    grid_shape: Coordinate
    initial_robot: Coordinate
    static_obstacles: tuple[Coordinate, ...]
    tasks: tuple[Task, ...]
    max_steps: int
    seed: int = 0
    dynamic_events: tuple[DynamicEvent, ...] = ()
    observation_mode: str = 'full'
    role: ScenarioRole = ScenarioRole.DEVELOPMENT
    mission_id: str = ''
    event_semantics: str = 'exogenous_schedule_v1'
    operating_mode: str = 'explicit'
    command: str | None = None

    def __post_init__(self) -> None:
        nonempty(self.scenario_id, 'scenario_id')
        shape = coordinate(self.grid_shape, 'grid_shape')
        if min(shape) < 2:
            raise ValueError('Grid dimensions must be >= 2')
        object.__setattr__(self, 'grid_shape', shape)
        object.__setattr__(self, 'initial_robot', coordinate(self.initial_robot, 'initial_robot'))
        object.__setattr__(self, 'static_obstacles', tuple(coordinate(p, 'obstacle') for p in self.static_obstacles))
        object.__setattr__(self, 'tasks', tuple(self.tasks))
        object.__setattr__(self, 'dynamic_events', tuple(self.dynamic_events))
        object.__setattr__(self, 'role', ScenarioRole(self.role))
        object.__setattr__(self, 'mission_id', self.mission_id or self.scenario_id)
        integer(self.max_steps, 'max_steps', 1); integer(self.seed, 'seed')
        if self.observation_mode not in {'full', 'partial'}:
            raise ValueError('observation_mode must be full or partial')
        if self.event_semantics != 'exogenous_schedule_v1':
            raise ValueError('Unsupported dynamic-event semantics')
        if self.operating_mode not in {'explicit', 'instruction', 'benchmark'}:
            raise ValueError('Unknown scenario operating mode')
        if self.operating_mode == 'instruction':
            nonempty(self.command, 'instruction command')
        elif self.command is not None:
            raise ValueError('Only an instruction scenario may carry a command')
        if not self.tasks or any(not isinstance(t, Task) or t.status != 'pending' for t in self.tasks):
            raise ValueError('Scenarios require one or more pending validated tasks')
        if len({t.task_id for t in self.tasks}) != len(self.tasks):
            raise ValueError('Duplicate task IDs')
        if len(set(self.static_obstacles)) != len(self.static_obstacles):
            raise ValueError('Duplicate static obstacles')
        cells = [self.initial_robot, *self.static_obstacles]
        cells += [p for t in self.tasks for p in [t.pickup, t.dropoff]]
        if any(not (0 <= x < shape[0] and 0 <= y < shape[1]) for x, y in cells):
            raise ValueError('Coordinate outside scenario grid')
        if self.initial_robot in self.static_obstacles or any(p in self.static_obstacles for t in self.tasks for p in (t.pickup, t.dropoff)):
            raise ValueError('Robot/task endpoint intersects static obstacle')
        # Static connectivity, independent of A*: validate every leg in the fixed task order.
        seen = {self.initial_robot}; todo = [self.initial_robot]; blocked = set(self.static_obstacles)
        while todo:
            x, y = todo.pop()
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                p = x + dx, y + dy
                if 0 <= p[0] < shape[0] and 0 <= p[1] < shape[1] and p not in blocked and p not in seen:
                    seen.add(p); todo.append(p)
        if any(p not in seen for t in self.tasks for p in (t.pickup, t.dropoff)):
            raise ValueError('Task is unreachable under static scenario')
        if any(not isinstance(e, DynamicEvent) for e in self.dynamic_events):
            raise ValueError('Dynamic events require validated DynamicEvent objects')
        if len({e.step for e in self.dynamic_events}) != len(self.dynamic_events):
            raise ValueError('At most one exogenous birth per step is supported')
        for event in self.dynamic_events:
            if not isinstance(event, DynamicEvent) or event.step > self.max_steps or event.lifetime > self.max_steps:
                raise ValueError('Dynamic event exceeds episode budget')
            x, y = event.cell
            if not (0 <= x < shape[0] and 0 <= y < shape[1]) or event.cell in blocked:
                raise ValueError('Invalid dynamic-event coordinate')

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scenario:
        data = dict(data)
        data['tasks'] = tuple(Task(**t) for t in data['tasks'])
        data['dynamic_events'] = tuple(DynamicEvent(**e) for e in data.get('dynamic_events', []))
        return cls(**data)


@dataclass(frozen=True)
class EnvironmentState:
    scenario_id: str
    mission_id: str
    grid_shape: Coordinate
    robot_pos: Coordinate
    static_obstacles: tuple[Coordinate, ...]
    dynamic_blocks: tuple[tuple[int, int, int], ...]  # row, col, expiry (inclusive step)
    tasks: tuple[Task, ...]
    current_task_index: int
    step_count: int
    max_steps: int
    execution_budget: int | None = None
    scenario_sha256: str = ''

    def __post_init__(self) -> None:
        nonempty(self.scenario_id, 'scenario_id'); nonempty(self.mission_id, 'mission_id')
        coordinate(self.grid_shape, 'grid_shape'); coordinate(self.robot_pos, 'robot_pos')
        integer(self.max_steps, 'max_steps', 1)
        if self.scenario_sha256 and (len(self.scenario_sha256)!=64 or any(c not in '0123456789abcdef' for c in self.scenario_sha256)):
            raise ValueError('Invalid scenario fingerprint')
        integer(self.current_task_index, 'current_task_index'); integer(self.step_count, 'step_count')
        if self.current_task_index > len(self.tasks) or not 0 <= self.step_count <= self.max_steps:
            raise ValueError('Invalid environment counters')
        if self.execution_budget is not None:
            integer(self.execution_budget, 'execution_budget', 1)
            if not self.step_count <= self.execution_budget <= self.max_steps:
                raise ValueError('Invalid execution budget')
        if not (0 <= self.robot_pos[0] < self.grid_shape[0] and 0 <= self.robot_pos[1] < self.grid_shape[1]):
            raise ValueError('Invalid robot position')
        if self.robot_pos in self.static_obstacles:
            raise ValueError('Robot inside static obstacle')
        if len({(x,y) for x,y,_ in self.dynamic_blocks}) != len(self.dynamic_blocks):
            raise ValueError('Duplicate dynamic cells')
        for x,y,expiry in self.dynamic_blocks:
            coordinate((x,y)); integer(expiry,'expiry')
            if not (x < self.grid_shape[0] and y < self.grid_shape[1]) or expiry < self.step_count or (x,y) in self.static_obstacles:
                raise ValueError('Invalid dynamic block state')
        for i, task in enumerate(self.tasks):
            expected = 'completed' if i < self.current_task_index else 'pending'
            if task.status != expected and not (i == self.current_task_index and task.status == 'picked'):
                raise ValueError('Task progress inconsistent with active index')

    def to_dict(self):
        return jsonable(self)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        for name in ['grid_shape', 'robot_pos']: data[name] = coordinate(data[name], name)
        data['static_obstacles'] = tuple(coordinate(p) for p in data['static_obstacles'])
        data['dynamic_blocks'] = tuple(tuple(p) for p in data['dynamic_blocks'])
        data['tasks'] = tuple(Task(**t) for t in data['tasks'])
        return cls(**data)


@dataclass(frozen=True)
class ControllerMetadata:
    requested_controller: str
    effective_controller: str
    observation_schema: str
    configuration: dict[str, Any] = field(default_factory=dict)
    checkpoint_identity: str | None = None
    fallback_occurred: bool = False
    fallback_reason: str | None = None
    oracle: bool = False

    def __post_init__(self) -> None:
        for name in ['requested_controller', 'effective_controller', 'observation_schema']:
            nonempty(getattr(self, name), name)
        if self.fallback_occurred and not self.fallback_reason:
            raise ValueError('Fallback requires a reason')
        if self.requested_controller != self.effective_controller and not self.fallback_occurred:
            raise ValueError('A controller substitution must be reported as fallback')


@dataclass(frozen=True)
class RecoveryDecision:
    action: str
    reason: str
    attempt: int
    at_step: int
    wait_steps: int = 0

    def __post_init__(self) -> None:
        if self.action not in {'wait', 'replan', 'invalidate_path', 'switch_to_astar', 'abort'}:
            raise ValueError('Unknown recovery action')
        nonempty(self.reason, 'recovery reason')
        integer(self.attempt, 'attempt'); integer(self.at_step, 'at_step'); integer(self.wait_steps, 'wait_steps')
        if self.action == 'wait' and self.wait_steps < 1:
            raise ValueError('Wait recovery requires a positive duration')


@dataclass(frozen=True)
class StepRecord:
    scenario_id: str
    mission_id: str
    step: int
    action: ControllerAction
    controller: str
    reward: float
    reward_components: dict[str, float]
    collision: bool
    state_before: EnvironmentState
    state_after: EnvironmentState
    cumulative_reward: float
    cumulative_collisions: int
    terminated: bool
    truncated: bool
    recovery: RecoveryDecision | None = None

    def __post_init__(self) -> None:
        integer(self.step, 'step', 1)
        if isinstance(self.action, bool):
            raise ValueError('Boolean is not a controller action')
        object.__setattr__(self, 'action', ControllerAction(self.action))
        if not math.isfinite(self.reward) or not math.isfinite(self.cumulative_reward):
            raise ValueError('Nonfinite reward')
        if not math.isclose(self.reward, sum(self.reward_components.values()), abs_tol=1e-9):
            raise ValueError('Reward components do not sum to reward')
        if self.state_before.mission_id != self.mission_id or self.state_after.mission_id != self.mission_id:
            raise ValueError('Step changed mission identity')
        if self.state_before.step_count != self.step-1 or self.state_after.step_count != self.step:
            raise ValueError('Step record clock mismatch')


@dataclass
class ExecutionContext:
    scenario_id: str
    mission_id: str
    metadata: ControllerMetadata
    steps: int = 0
    reward: float = 0.0
    collisions: int = 0
    pickups: int = 0
    recovery_attempts: int = 0
    reward_components: dict[str, float] = field(default_factory=lambda: {'time': 0., 'collision': 0., 'pickup': 0., 'delivery': 0.})
    records: list[StepRecord] = field(default_factory=list)
    recovery_decisions: list[RecoveryDecision] = field(default_factory=list)
    controller_changes: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        nonempty(self.scenario_id, 'scenario_id'); nonempty(self.mission_id, 'mission_id')
        integer(self.steps, 'steps'); integer(self.collisions, 'collisions')
        integer(self.pickups, 'pickups'); integer(self.recovery_attempts, 'recovery_attempts')
        if not math.isfinite(self.reward):
            raise ValueError('Nonfinite execution reward')


@dataclass(frozen=True)
class EpisodeResult:
    scenario_id: str
    mission_id: str
    role: str
    seed: int
    reward: float
    steps: int
    collisions: int
    pickups: int
    tasks_completed: int
    total_tasks: int
    success: bool
    terminated: bool
    truncated: bool
    termination_reason: str
    controller: ControllerMetadata
    controller_changes: tuple[dict[str, Any], ...]
    reward_components: dict[str, float]
    recovery_decisions: tuple[RecoveryDecision, ...]
    trajectory: tuple[StepRecord, ...]
    final_state: EnvironmentState
    reward_version: str = REWARD_VERSION
    action_version: str = ACTION_VERSION
    event_semantics: str = 'exogenous_schedule_v1'

    def __post_init__(self) -> None:
        nonempty(self.scenario_id,'scenario_id'); nonempty(self.mission_id,'mission_id')
        nonempty(self.termination_reason,'termination_reason'); ScenarioRole(self.role)
        integer(self.seed,'seed')
        integer(self.steps, 'steps'); integer(self.total_tasks, 'total_tasks', 1)
        if self.steps != len(self.trajectory) or not 0 <= self.tasks_completed <= self.total_tasks:
            raise ValueError('Episode counters are inconsistent')
        if self.success != (self.tasks_completed == self.total_tasks) or self.success != self.terminated:
            raise ValueError('Success and terminal task accounting disagree')
        if not math.isclose(self.reward, sum(r.reward for r in self.trajectory), abs_tol=1e-8):
            raise ValueError('Episode reward differs from trajectory')
        if not math.isclose(self.reward, sum(self.reward_components.values()), abs_tol=1e-8):
            raise ValueError('Episode reward components disagree')
        if self.collisions != sum(r.collision for r in self.trajectory):
            raise ValueError('Collision total differs from trajectory')
        if self.final_state.step_count != self.steps or self.final_state.current_task_index != self.tasks_completed:
            raise ValueError('Final state counters disagree')
        if len(self.final_state.tasks) != self.total_tasks or self.final_state.mission_id != self.mission_id:
            raise ValueError('Final mission/tasks disagree')
        if self.pickups != sum(r.reward_components.get('pickup',0) != 0 for r in self.trajectory):
            raise ValueError('Pickup accounting disagrees')
        if self.terminated and self.truncated:
            raise ValueError('Successful task termination takes precedence over budget truncation')

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)
