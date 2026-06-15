"""Entry point for training the PPO agent.

This script is a thin wrapper around the training routine defined in
``src/rl/train.py``. It exists under ``experiments/`` to make it easy to
launch training from the command line using a clear entry point.

Usage
-----
Run the following command from the project root to train the agent:

```
python experiments/run_training.py --config config.yaml
```

The trained model will be saved under ``models/ppo_manufacturing``.
"""

from __future__ import annotations

import argparse

import os
import sys

# Add project root to Python path so that 'src' can be imported
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.rl import train_agent


def main(config_path: str) -> None:
    train_agent(config_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO agent via experiment script")
    parser.add_argument(
        "--config", default="config.yaml", help="Path to YAML configuration file"
    )
    args = parser.parse_args()
    main(args.config)