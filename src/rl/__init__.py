"""Lightweight exports; importing A* does not import training, evaluation or Torch."""
from .rule_based import RuleBasedAgent


def train_agent(*args, **kwargs):
    from .train import main
    return main(*args, **kwargs)


def evaluate_agent(*args, **kwargs):
    from .evaluate import main
    return main(*args, **kwargs)


__all__ = ['train_agent', 'evaluate_agent', 'RuleBasedAgent']
