"""Thin plan -> canonical execution -> validated metric aggregation adapter."""
class Orchestrator:
    def __init__(self, env, planner, executor, evaluator, recovery_agent=None):
        self.env, self.planner, self.executor, self.evaluator = env, planner, executor, evaluator
        self.recovery_agent = recovery_agent

    def run_command(self, command, max_steps=500, allow_recovery=True, *, seed=0, on_step=None):
        from ..domain import jsonable
        from ..recovery import RecoveryPolicy
        plan = self.planner.plan(command)
        self.executor.recovery = self.recovery_agent if allow_recovery and self.recovery_agent else RecoveryPolicy(0)
        result = self.executor.run(tasks=plan, max_steps=max_steps, seed=seed, on_step=on_step)
        return {'plan':jsonable(plan), 'episode_result':result, 'metrics':self.evaluator.evaluate([result])}
