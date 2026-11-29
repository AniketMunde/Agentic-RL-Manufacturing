# Complete repository file inventory

Application and local artifacts before report generation. `.git` internals and installed `.venv` packages are excluded from application inventory; their role is described in report 01. Existing IDE/cache files are included. Nothing listed here was modified.

| Path | Bytes | Lines | Tracked at HEAD |
| --- | --- | --- | --- |
| `.gitignore` | 225 | - | yes |
| `.idea/.gitignore` | 103 | - | no |
| `.idea/agentic-rl-manufacturing.iml` | 672 | - | no |
| `.idea/inspectionProfiles/profiles_settings.xml` | 174 | - | no |
| `.idea/misc.xml` | 403 | - | no |
| `.idea/modules.xml` | 307 | - | no |
| `.idea/vcs.xml` | 185 | - | no |
| `.idea/workspace.xml` | 2518 | - | no |
| `.pytest_cache/.gitignore` | 39 | - | no |
| `.pytest_cache/CACHEDIR.TAG` | 191 | - | no |
| `.pytest_cache/README.md` | 310 | - | no |
| `.pytest_cache/v/cache/lastfailed` | 2 | - | no |
| `.pytest_cache/v/cache/nodeids` | 376 | - | no |
| `.pytest_cache/v/cache/stepwise` | 2 | - | no |
| `config.yaml` | 1250 | - | yes |
| `experiments/run_evaluation.py` | 1550 | 50 | yes |
| `experiments/run_training.py` | 1141 | 43 | yes |
| `models/ppo_manufacturing.zip` | 770839 | - | no |
| `requirements.txt` | 332 | - | yes |
| `results/agent_comparison.png` | 25114 | - | no |
| `results/comparison.csv` | 182 | - | no |
| `results/metrics_baseline.csv` | 735 | - | no |
| `results/metrics_rl.csv` | 801 | - | no |
| `results/training_reward_curve.png` | 50114 | - | no |
| `results/training_rewards.npy` | 696 | - | no |
| `src/__pycache__/__init__.cpython-310.pyc` | 504 | - | yes |
| `src/__pycache__/manufacturing_env.cpython-310.pyc` | 11949 | - | yes |
| `src/agents/__init__.py` | 604 | 21 | yes |
| `src/agents/__pycache__/__init__.cpython-310.pyc` | 757 | - | yes |
| `src/agents/__pycache__/__init__.cpython-313.pyc` | 778 | - | yes |
| `src/agents/__pycache__/evaluator_agent.cpython-310.pyc` | 2013 | - | yes |
| `src/agents/__pycache__/evaluator_agent.cpython-313.pyc` | 2029 | - | yes |
| `src/agents/__pycache__/executor_agent.cpython-310.pyc` | 5706 | - | yes |
| `src/agents/__pycache__/executor_agent.cpython-313.pyc` | 6815 | - | yes |
| `src/agents/__pycache__/orchestrator.cpython-310.pyc` | 2887 | - | yes |
| `src/agents/__pycache__/orchestrator.cpython-313.pyc` | 3350 | - | yes |
| `src/agents/__pycache__/planner_agent.cpython-310.pyc` | 3265 | - | yes |
| `src/agents/__pycache__/planner_agent.cpython-313.pyc` | 4339 | - | yes |
| `src/agents/__pycache__/recovery_agent.cpython-310.pyc` | 2778 | - | yes |
| `src/agents/__pycache__/recovery_agent.cpython-313.pyc` | 3124 | - | yes |
| `src/agents/evaluator_agent.py` | 1676 | 51 | yes |
| `src/agents/executor_agent.py` | 6450 | 172 | yes |
| `src/agents/orchestrator.py` | 2625 | 74 | yes |
| `src/agents/planner_agent.py` | 3657 | 94 | yes |
| `src/agents/recovery_agent.py` | 2453 | 69 | yes |
| `src/api/__pycache__/main.cpython-313.pyc` | 9592 | - | yes |
| `src/api/main.py` | 7443 | 242 | yes |
| `src/dashboard/dashboard.py` | 6566 | 250 | yes |
| `src/env/__init__.py` | 330 | 10 | yes |
| `src/env/__pycache__/__init__.cpython-310.pyc` | 508 | - | yes |
| `src/env/__pycache__/__init__.cpython-313.pyc` | 528 | - | yes |
| `src/env/__pycache__/manufacturing_env.cpython-310.pyc` | 11953 | - | yes |
| `src/env/__pycache__/manufacturing_env.cpython-313.pyc` | 18059 | - | yes |
| `src/env/manufacturing_env.py` | 14329 | 403 | yes |
| `src/rl/__init__.py` | 384 | 12 | yes |
| `src/rl/__pycache__/__init__.cpython-310.pyc` | 539 | - | yes |
| `src/rl/__pycache__/__init__.cpython-313.pyc` | 556 | - | yes |
| `src/rl/__pycache__/evaluate.cpython-310.pyc` | 4722 | - | yes |
| `src/rl/__pycache__/evaluate.cpython-313.pyc` | 6917 | - | yes |
| `src/rl/__pycache__/rule_based.cpython-310.pyc` | 4341 | - | yes |
| `src/rl/__pycache__/rule_based.cpython-313.pyc` | 6226 | - | yes |
| `src/rl/__pycache__/train.cpython-310.pyc` | 4236 | - | yes |
| `src/rl/__pycache__/train.cpython-313.pyc` | 5999 | - | yes |
| `src/rl/evaluate.py` | 5301 | 145 | yes |
| `src/rl/rule_based.py` | 6416 | 195 | yes |
| `src/rl/train.py` | 3988 | 128 | yes |
| `src/tests/__pycache__/test_agents.cpython-310-pytest-8.2.2.pyc` | 5658 | - | yes |
| `src/tests/__pycache__/test_env.cpython-310-pytest-8.2.2.pyc` | 2827 | - | yes |
| `src/tests/__pycache__/test_rl.cpython-310-pytest-8.2.2.pyc` | 2889 | - | yes |
| `src/tests/test_agents.py` | 2405 | 60 | yes |
| `src/tests/test_env.py` | 930 | 37 | yes |
| `src/tests/test_rl.py` | 1156 | 32 | yes |
| `src/utils/__pycache__/metrics.cpython-310.pyc` | 2387 | - | yes |
| `src/utils/__pycache__/metrics.cpython-313.pyc` | 2956 | - | yes |
| `src/utils/__pycache__/path_planning.cpython-310.pyc` | 2577 | - | yes |
| `src/utils/__pycache__/path_planning.cpython-313.pyc` | 3330 | - | yes |
| `src/utils/__pycache__/visualization.cpython-310.pyc` | 4292 | - | yes |
| `src/utils/__pycache__/visualization.cpython-313.pyc` | 6216 | - | yes |
| `src/utils/metrics.py` | 1950 | 55 | yes |
| `src/utils/path_planning.py` | 2944 | 87 | yes |
| `src/utils/visualization.py` | 4588 | 138 | yes |

## Source definitions and imports

### experiments/run_evaluation.py

Imports: `from __future__ import annotations`; `import argparse`; `import os`; `import sys`; `from src.rl import evaluate_agent`.

| Definition | Lines |
| --- | --- |
| `main` | 34-35 |

### experiments/run_training.py

Imports: `from __future__ import annotations`; `import argparse`; `import os`; `import sys`; `from src.rl import train_agent`.

| Definition | Lines |
| --- | --- |
| `main` | 33-34 |

### src/agents/__init__.py

Imports: `from .planner_agent import PlannerAgent`; `from .executor_agent import ExecutorAgent`; `from .evaluator_agent import EvaluatorAgent`; `from .recovery_agent import RecoveryAgent`; `from .orchestrator import Orchestrator`.

| Definition | Lines |
| --- | --- |

### src/agents/evaluator_agent.py

Imports: `from __future__ import annotations`; `from typing import List, Dict, Any`; `from ..utils.metrics import compute_metrics`.

| Definition | Lines |
| --- | --- |
| `EvaluatorAgent` | 16-51 |
| `__init__` | 19-20 |
| `evaluate` | 22-51 |

### src/agents/executor_agent.py

Imports: `from __future__ import annotations`; `from typing import List, Dict, Optional, Tuple, Any`; `import numpy as np`; `from ..env.manufacturing_env import ManufacturingEnv`; `from ..rl.rule_based import RuleBasedAgent`; `from stable_baselines3.common.base_class import BaseAlgorithm`.

| Definition | Lines |
| --- | --- |
| `ExecutorAgent` | 36-172 |
| `__init__` | 50-60 |
| `_step_rule_based` | 62-81 |
| `_step_rl` | 83-103 |
| `run` | 105-172 |

### src/agents/orchestrator.py

Imports: `from __future__ import annotations`; `from typing import Dict, Any, Optional, List`; `from ..env.manufacturing_env import ManufacturingEnv`; `from .planner_agent import PlannerAgent`; `from .executor_agent import ExecutorAgent`; `from .evaluator_agent import EvaluatorAgent`; `from .recovery_agent import RecoveryAgent`.

| Definition | Lines |
| --- | --- |
| `Orchestrator` | 22-74 |
| `__init__` | 25-37 |
| `run_command` | 39-74 |

### src/agents/planner_agent.py

Imports: `from __future__ import annotations`; `import re`; `from typing import List, Dict, Any, Optional`; `from langchain.chat_models import ChatOpenAI`; `from langchain.schema import HumanMessage`; `import json`.

| Definition | Lines |
| --- | --- |
| `PlannerAgent` | 23-94 |
| `__init__` | 26-38 |
| `plan` | 40-94 |

### src/agents/recovery_agent.py

Imports: `from __future__ import annotations`; `from typing import List, Dict, Any, Optional`; `from ..env.manufacturing_env import ManufacturingEnv`; `from .planner_agent import PlannerAgent`; `from .executor_agent import ExecutorAgent`; `from .evaluator_agent import EvaluatorAgent`.

| Definition | Lines |
| --- | --- |
| `RecoveryAgent` | 24-69 |
| `__init__` | 27-39 |
| `recover` | 41-69 |

### src/api/main.py

Imports: `from __future__ import annotations`; `import os`; `import yaml`; `from typing import List, Dict, Any, Optional`; `from fastapi import FastAPI, HTTPException`; `from pydantic import BaseModel`; `from ..env.manufacturing_env import ManufacturingEnv`; `from ..agents import PlannerAgent, ExecutorAgent, EvaluatorAgent, RecoveryAgent, Orchestrator`; `from stable_baselines3 import PPO`.

| Definition | Lines |
| --- | --- |
| `load_config` | 39-57 |
| `create_environment` | 60-74 |
| `load_rl_model` | 77-102 |
| `PlanRequest` | 131-133 |
| `RunRequest` | 136-140 |
| `EvaluateRequest` | 143-147 |
| `health` | 151-153 |
| `plan` | 157-171 |
| `run_episode` | 175-202 |
| `evaluate` | 206-242 |

### src/dashboard/dashboard.py

Imports: `from __future__ import annotations`; `import os`; `import sys`; `import time`; `from typing import Any, Dict, List`; `import streamlit as st`; `from src.env.manufacturing_env import ManufacturingEnv`; `from src.rl.rule_based import RuleBasedAgent`; `from src.agents.planner_agent import PlannerAgent`; `from stable_baselines3 import PPO`.

| Definition | Lines |
| --- | --- |
| `load_model` | 35-39 |
| `render_grid_html` | 42-96 |
| `task_table` | 99-111 |
| `run_live_episode` | 114-202 |
| `main` | 205-245 |

### src/env/__init__.py

Imports: `from .manufacturing_env import ManufacturingEnv, Task`.

| Definition | Lines |
| --- | --- |

### src/env/manufacturing_env.py

Imports: `from __future__ import annotations`; `import random`; `from dataclasses import dataclass, field`; `from typing import List, Optional, Tuple, Dict, Any`; `import numpy as np`; `import gymnasium as gym`; `from gymnasium import spaces`.

| Definition | Lines |
| --- | --- |
| `Task` | 50-69 |
| `ManufacturingEnv` | 72-403 |
| `__init__` | 93-128 |
| `_generate_obstacles` | 130-141 |
| `_generate_tasks` | 143-163 |
| `_update_dynamic_blocks` | 165-191 |
| `_get_current_task` | 193-197 |
| `_move_robot` | 199-223 |
| `_compute_observation` | 225-246 |
| `reset` | 248-296 |
| `step` | 298-366 |
| `render` | 368-399 |
| `close` | 401-403 |

### src/rl/__init__.py

Imports: `from .train import main as train_agent`; `from .evaluate import main as evaluate_agent`; `from .rule_based import RuleBasedAgent`.

| Definition | Lines |
| --- | --- |

### src/rl/evaluate.py

Imports: `from __future__ import annotations`; `import argparse`; `import csv`; `import os`; `import yaml`; `from typing import Any, Dict, List`; `from stable_baselines3 import PPO`; `from stable_baselines3.common.vec_env import DummyVecEnv`; `from ..env import ManufacturingEnv`; `from ..utils.metrics import compute_metrics`; `from ..utils.visualization import plot_comparison`; `from .rule_based import RuleBasedAgent`.

| Definition | Lines |
| --- | --- |
| `build_env` | 37-45 |
| `evaluate_rl_agent` | 48-81 |
| `evaluate_baseline` | 84-91 |
| `save_results_csv` | 94-103 |
| `main` | 106-136 |

### src/rl/rule_based.py

Imports: `from __future__ import annotations`; `from typing import Dict, Any`; `import numpy as np`; `from ..env import ManufacturingEnv, Task`; `from ..utils.path_planning import astar_path`.

| Definition | Lines |
| --- | --- |
| `RuleBasedAgent` | 20-195 |
| `__init__` | 23-26 |
| `reset` | 28-34 |
| `compute_action` | 36-90 |
| `run_episode` | 92-195 |

### src/rl/train.py

Imports: `from __future__ import annotations`; `import argparse`; `import os`; `import yaml`; `from typing import Any, Dict, List`; `import numpy as np`; `from stable_baselines3 import PPO`; `from stable_baselines3.common.vec_env import DummyVecEnv`; `from stable_baselines3.common.callbacks import BaseCallback`; `from ..env import ManufacturingEnv`; `from ..utils.visualization import plot_training_curve`.

| Definition | Lines |
| --- | --- |
| `RewardTrackerCallback` | 36-55 |
| `build_envs` | 58-72 |
| `main` | 75-119 |
| `__init__` | 39-42 |
| `_on_step` | 44-55 |
| `make_env` | 69-70 |

### src/tests/test_agents.py

Imports: `from __future__ import annotations`; `import os`; `import sys`; `from src.env.manufacturing_env import ManufacturingEnv`; `from src.agents import PlannerAgent, ExecutorAgent, EvaluatorAgent, RecoveryAgent, Orchestrator`.

| Definition | Lines |
| --- | --- |
| `test_planner_parses_command` | 23-30 |
| `test_executor_returns_metrics` | 33-38 |
| `test_evaluator_computes_metrics` | 41-48 |
| `test_orchestrator_runs_command` | 51-60 |

### src/tests/test_env.py

Imports: `from __future__ import annotations`; `import os`; `import sys`; `from src.env.manufacturing_env import ManufacturingEnv`.

| Definition | Lines |
| --- | --- |
| `test_environment_reset_and_step` | 15-37 |

### src/tests/test_rl.py

Imports: `from __future__ import annotations`; `import os`; `import sys`; `from src.env.manufacturing_env import ManufacturingEnv`; `from src.rl.rule_based import RuleBasedAgent`.

| Definition | Lines |
| --- | --- |
| `test_rule_based_agent_runs_episode` | 17-32 |

### src/utils/metrics.py

Imports: `from __future__ import annotations`; `from typing import List, Dict`.

| Definition | Lines |
| --- | --- |
| `compute_metrics` | 15-55 |

### src/utils/path_planning.py

Imports: `from __future__ import annotations`; `from typing import Dict, List, Optional, Tuple, Set`; `import heapq`.

| Definition | Lines |
| --- | --- |
| `astar_path` | 17-87 |
| `heuristic` | 52-53 |

### src/utils/visualization.py

Imports: `from __future__ import annotations`; `import os`; `from typing import List, Dict, Optional`; `import numpy as np`; `import matplotlib.pyplot as plt`; `from PIL import Image`.

| Definition | Lines |
| --- | --- |
| `plot_training_curve` | 20-40 |
| `plot_comparison` | 43-83 |
| `grid_to_image` | 86-138 |

