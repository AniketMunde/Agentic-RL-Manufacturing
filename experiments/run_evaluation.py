"""Entry point for evaluating the trained agent and baseline.

This script wraps the evaluation routine defined in ``src/rl/evaluate.py``.
It is placed under ``experiments/`` so that evaluations can be invoked
conveniently from the command line without needing to know the module
paths of the core implementation.

Usage
-----
Run the following command from the project root:

```
python experiments/run_evaluation.py --config config.yaml --model models/ppo_manufacturing --episodes 20
```

Evaluation results will be saved in the ``results/`` directory.
"""

from __future__ import annotations

import argparse

import os
import sys

# Add project root to Python path so that 'src' can be imported
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rl import evaluate_agent


def main(config_path: str, model_path: str, episodes: int) -> None:
    evaluate_agent(config_path, model_path, episodes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained agent and baseline")
    parser.add_argument(
        "--config", default="config.yaml", help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--model", default="models/ppo_manufacturing", help="Path to the trained model"
    )
    parser.add_argument(
        "--episodes", type=int, default=20, help="Number of episodes for evaluation"
    )
    args = parser.parse_args()
    main(args.config, args.model, args.episodes)