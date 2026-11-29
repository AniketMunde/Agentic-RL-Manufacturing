"""Paired evaluations through RolloutRunner, including trivial baselines and no fallback PPO."""
from __future__ import annotations
from collections import Counter
import json
import math
from pathlib import Path
import time
import numpy as np
from ...domain import ControllerAction, ControllerMetadata, jsonable
from ...execution import PPOController, RolloutRunner
from ...recovery import RecoveryPolicy
from ...rl.rule_based import RuleBasedAgent
from ...scenarios import load_scenario, scenario_fingerprint
from ...utils.path_planning import astar_path
from .curriculum import CurriculumEnv, STAGES, assert_development_role


class TrivialController:
    def __init__(self, name, seed=0):
        if name not in {'random', 'always_stay', 'greedy'}:
            raise ValueError('Unknown baseline')
        self.name, self.seed = name, seed
        self.rng = np.random.default_rng(seed)

    def reset(self):
        # Runner recovery also calls reset. Rewinding randomness here would turn
        # an unlucky collision into a deterministic repeated-collision policy.
        pass

    def act(self, observation):
        if self.name == 'always_stay':
            return ControllerAction.STAY
        if self.name == 'random':
            return ControllerAction(int(self.rng.integers(5)))
        grid = observation['grid']
        robot = np.argwhere(grid[:, :, 3] > .5)[0]
        goal = np.argwhere(grid[:, :, 6] > .5)[0]
        # Greedy Manhattan action with fixed action-order tie breaking, no obstacle search.
        choices = []
        for action, delta in enumerate([(-1,0), (1,0), (0,-1), (0,1), (0,0)]):
            target = robot + delta
            if np.all(target >= 0) and np.all(target < grid.shape[:2]):
                choices.append((int(np.abs(target-goal).sum()), action))
        return ControllerAction(min(choices)[1])


class TimedController:
    def __init__(self, controller):
        self.controller = controller
        self.latencies = []

    def reset(self):
        self.controller.reset()
        self.latencies = []

    def act(self, observation):
        start = time.perf_counter()
        action = self.controller.act(observation)
        self.latencies.append(time.perf_counter()-start)
        return action

    @property
    def last_path_result(self):
        return getattr(self.controller, 'last_path_result', None)


def wilson(successes, n, z=1.96):
    if not n:
        return [None, None]
    p = successes/n
    denominator = 1+z*z/n
    midpoint = (p+z*z/(2*n))/denominator
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    return [max(0., midpoint-half), min(1., midpoint+half)]


def optimal_static_steps(scenario, stage):
    robot = scenario.initial_robot
    steps = 0
    for index, task in enumerate(scenario.tasks):
        targets = [task.dropoff] if stage == 1 and index == 0 else [task.pickup, task.dropoff]
        for target in targets:
            path = astar_path(scenario.grid_shape, robot, target, set(scenario.static_obstacles), set())
            if path is None:
                raise ValueError('Unreachable benchmark task')
            steps += max(1, len(path))
            robot = target
    return steps


def evaluate_episode(stage, scenario, controller, *, name, checkpoint_hash=None):
    assert_development_role(scenario)
    env = CurriculumEnv(stage, fixed_scenario=scenario)
    timed = TimedController(controller)
    metadata = ControllerMetadata(name, name, env.schema_version,
        {'fallback_allowed':False, 'deterministic':name != 'random', 'curriculum_stage':stage,
         'information':'public_v2_full', 'recovery':'bounded same-mission, no controller switching'}, checkpoint_hash)
    start = time.perf_counter()
    try:
        # Enough diagnostic recovery decisions to run the entire finite horizon.
        result = RolloutRunner(env, timed, metadata, RecoveryPolicy(STAGES[stage].execution_budget+1),
                               stall_limit=8).run(scenario=scenario, max_steps=STAGES[stage].execution_budget)
    finally:
        env.close()
    elapsed = time.perf_counter()-start
    actions = Counter(int(record.action) for record in result.trajectory)
    initial = scenario.initial_robot
    positions = [initial]+[record.state_after.robot_pos for record in result.trajectory]
    oscillations = sum(a == c and a != b for a,b,c in zip(positions, positions[1:], positions[2:]))
    progress = 0
    for record in result.trajectory:
        state = record.state_before
        task = state.tasks[state.current_task_index]
        target = task.dropoff if task.status == 'picked' else task.pickup
        distance = lambda p: sum(abs(a-b) for a,b in zip(p, target))
        progress += distance(state.robot_pos)-distance(record.state_after.robot_pos)
    shortest = optimal_static_steps(scenario, stage)
    row = {'stage':stage, 'scenario_id':scenario.scenario_id, 'scenario_sha256':scenario_fingerprint(scenario),
           'scenario_seed':scenario.seed, 'controller':name, 'effective_controller':result.controller.effective_controller,
           'checkpoint_sha256':checkpoint_hash, 'fallback_occurred':result.controller.fallback_occurred,
           'success':result.success, 'completion':result.tasks_completed/result.total_tasks,
           'deliveries':result.tasks_completed, 'pickups':result.pickups, 'steps':result.steps,
           'reward_v1':result.reward, 'collisions':result.collisions,
           'collision_rate':result.collisions/max(1,result.steps), 'timeout':result.truncated,
           'termination_reason':result.termination_reason,
           'action_counts':[actions[k] for k in range(5)], 'stay_fraction':actions[4]/max(1,result.steps),
           'goal_distance_progress':progress, 'oscillation_fraction':oscillations/max(1,result.steps-1),
           'static_shortest_steps':shortest,
           'path_efficiency_success_only':shortest/result.steps if result.success else None,
           'recovery_events':len(result.recovery_decisions),
           'mean_inference_ms':1000*float(np.mean(timed.latencies)),
           'episode_wall_seconds':elapsed, 'execution_cost':{'steps':result.steps,'collisions':result.collisions,
                                                            'recovery_events':len(result.recovery_decisions)}}
    return row, result


def aggregate(rows):
    if not rows:
        raise ValueError('No evaluation episodes')
    n = len(rows)
    mean = lambda key: float(np.mean([r[key] for r in rows]))
    steps = sum(r['steps'] for r in rows)
    successes = sum(r['success'] for r in rows)
    efficiency = [r['path_efficiency_success_only'] for r in rows if r['success']]
    actions = np.sum([r['action_counts'] for r in rows], axis=0).tolist()
    return {'episodes':n, 'successes':successes, 'success_rate':successes/n,
            'success_wilson95_conditional_on_policy':wilson(successes,n),
            'completion_rate':mean('completion'), 'mean_reward_v1':mean('reward_v1'),
            'mean_collisions':mean('collisions'), 'collision_rate_per_action':sum(r['collisions'] for r in rows)/steps,
            'mean_steps_all':mean('steps'), 'mean_steps_success_only':float(np.mean([r['steps'] for r in rows if r['success']])) if successes else None,
            'timeout_rate':mean('timeout'), 'stay_fraction':actions[4]/steps, 'action_counts':actions,
            'goal_distance_progress_mean':mean('goal_distance_progress'),
            'oscillation_fraction_mean':mean('oscillation_fraction'),
            'path_efficiency_success_only':float(np.mean(efficiency)) if efficiency else None,
            'mean_recovery_events':mean('recovery_events'), 'mean_inference_ms':mean('mean_inference_ms'),
            'total_execution_steps':steps, 'total_execution_collisions':sum(r['collisions'] for r in rows),
            'total_episode_wall_seconds':sum(r['episode_wall_seconds'] for r in rows),
            'effective_controllers':sorted({r['effective_controller'] for r in rows}),
            'fallback_count':sum(r['fallback_occurred'] for r in rows)}


def load_bank(root, stage, role):
    if role not in {'debugging','validation'}:
        raise PermissionError('Only debugging and validation rollouts are authorized')
    root = Path(root)
    manifest = json.loads((root/'manifest.json').read_text())
    scenarios = []
    for entry in manifest['entries']:
        if entry['stage'] == stage and entry['role'] == role:
            scenario = load_scenario(root/entry['path'])
            assert scenario_fingerprint(scenario) == entry['sha256']
            assert_development_role(scenario)
            scenarios.append(scenario)
    return scenarios


def evaluate_policy(stage, scenarios, name, *, model=None, checkpoint_hash=None, output=None):
    rows, trajectories = [], []
    kept = Counter()
    for scenario in scenarios:
        controller = (PPOController(model) if name == 'ppo' else RuleBasedAgent() if name == 'astar'
                      else TrivialController(name, scenario.seed+900_000))
        row, result = evaluate_episode(stage, scenario, controller, name=name, checkpoint_hash=checkpoint_hash)
        rows.append(row)
        category = 'success' if row['success'] else 'failure'
        if kept[category] < 2:
            trajectories.append({'category':category, 'result':result.to_dict()})
            kept[category] += 1
    payload = {'aggregate':aggregate(rows), 'episodes':rows,
               'representative_trajectories':trajectories,
               'trajectory_selection':'first two successes and failures in fixed scenario order'}
    if output:
        with Path(output).open('x', encoding='utf-8') as stream:
            json.dump(payload, stream, indent=2)
    return payload
