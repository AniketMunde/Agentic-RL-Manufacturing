"""Bounded deterministic recovery decisions. Never resets or resamples a mission."""
from __future__ import annotations
import numpy as np
from .domain import RecoveryDecision, integer


class RecoveryPolicy:
    def __init__(self, max_retries: int = 10, allow_fallback: bool = False):
        integer(max_retries, 'max_retries')
        if not isinstance(allow_fallback, bool): raise ValueError('allow_fallback must be boolean')
        self.max_retries = max_retries
        self.allow_fallback = allow_fallback

    def decide(self, reason: str, observation, *, attempts: int, step: int, controller: str) -> RecoveryDecision:
        integer(attempts, 'attempts'); integer(step, 'step')
        if attempts >= self.max_retries:
            return RecoveryDecision('abort', 'recovery_budget_exhausted:' + reason, attempts, step)
        attempt = attempts + 1
        if reason in {'no_route', 'invalid_scenario'}:
            return RecoveryDecision('abort', reason, attempt, step)
        if self.allow_fallback and controller != 'astar':
            return RecoveryDecision('switch_to_astar', reason, attempt, step)
        if reason == 'temporarily_blocked':
            # All input comes from the same declared observation available to the controller.
            ttl = observation['grid'][:, :, 2]
            horizon = observation['schedule'].shape[0]
            positive = ttl[ttl > 0]
            wait = max(1, int(round(float(positive.min()) * horizon))) if positive.size else 1
            return RecoveryDecision('wait', reason, attempt, step, wait_steps=wait)
        return RecoveryDecision('invalidate_path', reason, attempt, step)
