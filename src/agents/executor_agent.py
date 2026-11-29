"""Execution adapter. Episode semantics live exclusively in RolloutRunner."""
from ..domain import ControllerMetadata, TaskPlan
from ..execution import PPOController, RolloutRunner, select_controller, IncompatibleCheckpointError
from ..recovery import RecoveryPolicy
from ..scenarios import generate_scenario
from ..env import ManufacturingEnv


class ExecutorAgent:
    def __init__(self, env, model=None, use_rl=False, *, model_path=None, allow_fallback=False, recovery=None):
        self.env, self.model, self.use_rl = env, model, use_rl
        self.model_path, self.allow_fallback = model_path, allow_fallback
        self.recovery = recovery or RecoveryPolicy(10)

    def run(self, tasks=None, max_steps=500, render=False, *, scenario=None, seed=0, on_step=None):
        if tasks is not None:
            if not isinstance(tasks, TaskPlan):
                raise ValueError('Executor tasks must be a validated TaskPlan')
            if scenario is not None:
                raise ValueError('Supply either a plan or a scenario')
            scenario = generate_scenario(grid_shape=self.env.grid_shape, num_obstacles=self.env.num_obstacles,
                num_tasks=len(tasks.tasks), max_steps=self.env.max_steps, dynamic_block_prob=self.env.dynamic_block_prob,
                seed=seed, plan=tasks, observation_mode=self.env.observation_mode)
        if scenario is not None:
            env = ManufacturingEnv(scenario=scenario)
        else:
            env = self.env  # Explicit benchmark/random mode for legacy CLI callers only.
        if self.model is not None and self.use_rl:
            raise IncompatibleCheckpointError('In-memory PPO objects lack versioned checkpoint provenance; use a v2 checkpoint manifest')
        else:
            controller, metadata = select_controller(env, 'ppo' if self.use_rl else 'astar',
                model_path=self.model_path, allow_fallback=self.allow_fallback)
        self.env = env
        return RolloutRunner(env, controller, metadata, self.recovery, on_step=on_step, render=render).run(
            scenario=scenario, max_steps=max_steps).to_dict()
