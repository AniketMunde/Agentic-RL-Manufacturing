"""Canonical rollout semantics shared by CLI, API, UI, adapters and tests."""
from __future__ import annotations
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Callable
import numpy as np
from .domain import ControllerAction, ControllerMetadata, EpisodeResult, ExecutionContext, StepRecord, integer
from .recovery import RecoveryPolicy
from .rl.rule_based import RuleBasedAgent
from .utils.path_planning import PathStatus


class ControllerUnavailableError(ValueError):
    pass


class IncompatibleCheckpointError(ControllerUnavailableError):
    pass


class PPOController:
    name = 'ppo'

    def __init__(self, model):
        self.model = model

    def reset(self):
        pass

    def act(self, observation):
        action, _ = self.model.predict(observation, deterministic=True)
        return ControllerAction(int(np.asarray(action).item()))


def select_controller(env, requested='astar', *, model_path=None, allow_fallback=False):
    if requested not in {'astar', 'ppo'}:
        raise ValueError('Controller must be astar or ppo')
    if not isinstance(allow_fallback, bool):
        raise ValueError('allow_fallback must be boolean')
    config = {'deterministic': True} if requested == 'ppo' else {'replan_each_action': True}
    identity = None
    if requested == 'astar':
        return RuleBasedAgent(), ControllerMetadata(requested, 'astar', env.schema_version, config)
    try:
        path = Path(model_path) if model_path else None
        if path and not path.suffix:
            path = path.with_suffix('.zip')
        if path is None or not path.is_file():
            raise ControllerUnavailableError('PPO checkpoint is missing')
        identity = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest_path = path.with_suffix('.manifest.json')
        if not manifest_path.is_file():
            raise IncompatibleCheckpointError('Checkpoint has no v2 contract manifest; historical v1 PPO is unsupported')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if 'curriculum_stage' in manifest and manifest['curriculum_stage'] != getattr(env, 'stage', None):
            raise IncompatibleCheckpointError('Checkpoint requires its declared curriculum initialization and finite-budget semantics')
        if manifest.get('sha256') != identity or manifest.get('observation_contract') != json.loads(json.dumps(env.observation_contract())):
            raise IncompatibleCheckpointError('Checkpoint hash/observation contract does not match this scenario')
        from stable_baselines3 import PPO
        model = PPO.load(path, device='cpu')
        if model.observation_space != env.observation_space or model.action_space != env.action_space:
            raise IncompatibleCheckpointError('Checkpoint Gymnasium spaces are incompatible')
        return PPOController(model), ControllerMetadata(requested, 'ppo', env.schema_version, config, identity)
    except (ControllerUnavailableError, OSError, ValueError, ImportError, KeyError) as exc:
        if not allow_fallback:
            if isinstance(exc, ControllerUnavailableError):
                raise
            raise ControllerUnavailableError(f'PPO checkpoint could not be loaded: {exc}') from exc
        return RuleBasedAgent(), ControllerMetadata(requested, 'astar', env.schema_version,
            {**config, 'effective_configuration': {'replan_each_action': True}}, identity, True, str(exc))


class RolloutRunner:
    def __init__(self, env, controller, metadata: ControllerMetadata,
                 recovery: RecoveryPolicy | None = None, *, on_step: Callable[[StepRecord], None] | None = None,
                 render=False, stall_limit=8):
        if metadata.observation_schema != env.schema_version:
            raise ValueError('Controller/environment observation schemas disagree')
        integer(stall_limit, 'stall_limit', 1)
        self.env, self.controller, self.metadata = env, controller, metadata
        self.recovery = recovery or RecoveryPolicy(0)
        self.on_step, self.render, self.stall_limit = on_step, render, stall_limit

    def run(self, *, scenario=None, max_steps=None) -> EpisodeResult:
        limit = self.env.max_steps if max_steps is None else integer(max_steps, 'max_steps', 1)
        limit = min(limit, self.env.max_steps)
        obs, info = self.env.reset(options={'scenario': scenario} if scenario else None)
        self.env.set_execution_budget(limit)
        obs = self.env._compute_observation()
        scenario = self.env.scenario
        context = ExecutionContext(scenario.scenario_id, scenario.mission_id, self.metadata)
        self.controller.reset()
        forced_wait = stagnant = 0
        terminated = truncated = False
        reason = 'running'
        while context.steps < limit:
            before = self.env.snapshot()
            using_wait = forced_wait > 0
            step_controller = context.metadata.effective_controller
            try:
                action = ControllerAction.STAY if using_wait else self.controller.act(obs)
                if using_wait: forced_wait -= 1
                if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
                    raise ValueError('Controller returned a non-integer action')
                action = ControllerAction(int(action))
            except (ValueError, TypeError, RuntimeError) as exc:
                reason = f'controller_error:{type(exc).__name__}:{exc}'
                break
            obs, reward, terminated, truncated, info = self.env.step(action)
            context.steps += 1; context.reward += reward
            context.collisions += int(info['collision'])
            context.pickups += int(info['reward_components']['pickup'] != 0)
            for name, value in info['reward_components'].items(): context.reward_components[name] += value
            after = self.env.snapshot()
            stagnant = stagnant + 1 if (before.robot_pos, before.current_task_index, [t.status for t in before.tasks]) == (
                after.robot_pos, after.current_task_index, [t.status for t in after.tasks]) else 0
            decision = None
            if not terminated and not truncated and context.steps < limit and not using_wait:
                status = getattr(getattr(self.controller, 'last_path_result', None), 'status', None)
                failure = ('collision' if info['collision'] else
                           status.value if status in {PathStatus.TEMPORARILY_BLOCKED, PathStatus.NO_ROUTE, PathStatus.INVALID_SCENARIO}
                           else 'stalled' if stagnant >= self.stall_limit else None)
                if failure:
                    decision = self.recovery.decide(failure, obs, attempts=context.recovery_attempts,
                                                   step=context.steps, controller=step_controller)
                    context.recovery_attempts = decision.attempt
                    context.recovery_decisions.append(decision)
                    if decision.action == 'abort': reason = decision.reason
                    elif decision.action == 'wait': forced_wait = decision.wait_steps
                    elif decision.action == 'switch_to_astar':
                        self.controller = RuleBasedAgent()
                        context.controller_changes.append({'at_step': context.steps, 'from': step_controller,
                            'to': 'astar', 'reason': decision.reason})
                        context.metadata = replace(context.metadata, effective_controller='astar', fallback_occurred=True,
                            fallback_reason=decision.reason,
                            configuration={**context.metadata.configuration, 'effective_configuration': {'replan_each_action': True}})
                    else: self.controller.reset()
                    stagnant = 0
            record = StepRecord(context.scenario_id, context.mission_id, context.steps, action, step_controller,
                reward, info['reward_components'], info['collision'], before, after, context.reward,
                context.collisions, terminated, truncated or (context.steps == limit and not terminated), decision)
            context.records.append(record)
            if self.render: self.env.render()
            if self.on_step: self.on_step(record)
            if terminated or truncated or (decision and decision.action == 'abort'): break
        if terminated: reason = 'success'
        elif truncated: reason = info['termination_reason']
        elif context.steps == limit: reason = 'runner_budget'; truncated = True
        return EpisodeResult(context.scenario_id, context.mission_id, scenario.role.value, scenario.seed,
            context.reward, context.steps, context.collisions, context.pickups, self.env.current_task_index,
            len(self.env.tasks), bool(terminated), bool(terminated), bool(truncated), reason, context.metadata,
            tuple(context.controller_changes), context.reward_components, tuple(context.recovery_decisions),
            tuple(context.records), self.env.snapshot())
