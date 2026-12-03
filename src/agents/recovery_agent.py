"""Compatibility name for the deterministic, state-preserving recovery policy."""
from ..recovery import RecoveryPolicy


class RecoveryAgent(RecoveryPolicy):
    def __init__(self, env=None, planner=None, executor=None, evaluator=None, max_retries=10, *, allow_fallback=False):
        super().__init__(max_retries, allow_fallback)
        self.env = env

    def recover(self, command=None, max_steps=None):
        raise ValueError('Fresh-scene retry was removed; pass this policy to the canonical runner')
