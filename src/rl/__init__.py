"""Reinforcement learning utilities package.

This package contains scripts and helpers for training, evaluating,
and comparing reinforcement learning agents as well as the rule-based
baseline.
"""

from .train import main as train_agent
from .evaluate import main as evaluate_agent
from .rule_based import RuleBasedAgent

__all__ = ["train_agent", "evaluate_agent", "RuleBasedAgent"]