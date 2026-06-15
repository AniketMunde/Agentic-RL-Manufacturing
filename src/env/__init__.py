"""Environment package for the agentic manufacturing RL project.

This package contains custom Gymnasium environments used throughout the
project. Currently, the main environment is ``ManufacturingEnv`` in
``manufacturing_env.py``.
"""

from .manufacturing_env import ManufacturingEnv, Task

__all__ = ["ManufacturingEnv", "Task"]