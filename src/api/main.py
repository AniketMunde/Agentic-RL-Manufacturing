"""FastAPI backend for the Agentic RL Manufacturing project.

This module exposes a RESTful API that allows clients to plan,
execute and evaluate tasks in the manufacturing simulation. It wraps
the orchestrator and associated agents to provide simple JSON
interfaces for interacting with the system. The API avoids requiring
paid API keys and will operate even when the RL model is not
available by falling back to the rule‑based controller.
"""

from __future__ import annotations

import os
import yaml
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ..env.manufacturing_env import ManufacturingEnv
from ..agents import (
    PlannerAgent,
    ExecutorAgent,
    EvaluatorAgent,
    RecoveryAgent,
    Orchestrator,
)

try:
    from stable_baselines3 import PPO
except ImportError:
    PPO = None  # type: ignore


# -----------------------------------------------------------------------------
# Configuration loading
# -----------------------------------------------------------------------------

def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load YAML configuration from the project root.

    Parameters
    ----------
    config_path : str
        Path to the YAML configuration file relative to project root.

    Returns
    -------
    dict
        Parsed configuration dictionary.
    """
    try:
        with open(os.path.join(os.path.dirname(__file__), "..", "..", config_path), "r") as f:
            cfg = yaml.safe_load(f)
        return cfg
    except Exception as exc:
        raise RuntimeError(f"Failed to load configuration from {config_path}: {exc}")


def create_environment(env_config: Dict[str, Any]) -> ManufacturingEnv:
    """Create a manufacturing environment from config dictionary."""
    # Extract relevant keys; ignore unknown keys
    grid_size = env_config.get("grid_size", 10)
    num_obstacles = env_config.get("num_obstacles", 15)
    num_tasks = env_config.get("num_tasks", 3)
    max_steps = env_config.get("max_steps", 200)
    dynamic_block_prob = env_config.get("dynamic_block_prob", 0.02)
    return ManufacturingEnv(
        grid_size=grid_size,
        num_obstacles=num_obstacles,
        num_tasks=num_tasks,
        max_steps=max_steps,
        dynamic_block_prob=dynamic_block_prob,
    )


def load_rl_model(model_path: str) -> Optional[Any]:
    """Attempt to load a PPO model from disk.

    Parameters
    ----------
    model_path : str
        Path to the saved model file (without extension if zipped).

    Returns
    -------
    BaseAlgorithm or None
        The loaded model, or ``None`` if loading fails or the
        dependency is unavailable.
    """
    if PPO is None:
        return None
    # Accept both .zip and directory formats
    if not os.path.exists(model_path) and os.path.exists(model_path + ".zip"):
        model_path += ".zip"
    if not os.path.exists(model_path):
        return None
    try:
        model = PPO.load(model_path)
        return model
    except Exception:
        return None


# -----------------------------------------------------------------------------
# FastAPI setup
# -----------------------------------------------------------------------------

cfg = load_config("config.yaml")

env_config = cfg.get("env", {})
agent_config = cfg.get("agent", {})
rl_config = cfg.get("rl", {})
env = create_environment(env_config)

# Load RL model if present
model_path = os.path.join(os.path.dirname(__file__), "..", "..", "models", rl_config.get("model_name", "ppo_manufacturing"))
model = load_rl_model(model_path)

# Instantiate agents
planner = PlannerAgent(use_llm=agent_config.get("use_llm", False))
executor = ExecutorAgent(env=env, model=model, use_rl=bool(model))
evaluator = EvaluatorAgent()
recovery = RecoveryAgent(env=env, planner=planner, executor=executor, evaluator=evaluator, max_retries=agent_config.get("max_retries", 1))

orchestrator = Orchestrator(env=env, planner=planner, executor=executor, evaluator=evaluator, recovery_agent=recovery)

app = FastAPI(title="Agentic RL Manufacturing API")


class PlanRequest(BaseModel):
    """Request model for planning endpoint."""
    command: str


class RunRequest(BaseModel):
    """Request model for running an episode."""
    command: str
    use_rl: Optional[bool] = None
    max_steps: int = 500


class EvaluateRequest(BaseModel):
    """Request model for evaluation endpoint."""
    episodes: int = 10
    use_rl: Optional[bool] = None
    max_steps: int = 500


@app.get("/health")
def health() -> Dict[str, str]:
    """Health check endpoint to verify API availability."""
    return {"status": "ok"}


@app.post("/plan")
def plan(req: PlanRequest) -> Dict[str, Any]:
    """Translate a natural language instruction into a structured plan.

    Parameters
    ----------
    req : PlanRequest
        Contains the command string to parse.

    Returns
    -------
    dict
        The structured plan produced by the planner.
    """
    plan = planner.plan(req.command)
    return {"plan": plan}


@app.post("/run_episode")
def run_episode(req: RunRequest) -> Dict[str, Any]:
    """Execute a single episode based on a natural language command.

    The executor runs with either the RL model or the rule‑based
    controller depending on ``req.use_rl``. If ``use_rl`` is not
    provided, it defaults to the current setting of the executor.

    Parameters
    ----------
    req : RunRequest
        Contains the command, optional ``use_rl`` flag and maximum
        number of steps.

    Returns
    -------
    dict
        Outcome of the execution including the plan, raw episode
        results and aggregated metrics. May include recovery result if
        execution failed and recovery was attempted.
    """
    # Temporarily override executor's RL usage if specified
    original_use_rl = executor.use_rl
    if req.use_rl is not None:
        executor.use_rl = req.use_rl and executor.model is not None
    outcome = orchestrator.run_command(req.command, max_steps=req.max_steps)
    # Restore original RL usage
    executor.use_rl = original_use_rl
    return outcome


@app.post("/evaluate")
def evaluate(req: EvaluateRequest) -> Dict[str, Any]:
    """Run multiple episodes and return aggregated metrics.

    This endpoint evaluates the agent (RL or rule‑based) over a number
    of episodes and returns both per‑episode results and summary
    statistics.

    Parameters
    ----------
    req : EvaluateRequest
        Contains the number of episodes, optional ``use_rl`` flag and
        maximum steps per episode.

    Returns
    -------
    dict
        Aggregated metrics, list of raw episode results and the
        agent type used.
    """
    # Temporarily override RL usage
    original_use_rl = executor.use_rl
    if req.use_rl is not None:
        executor.use_rl = req.use_rl and executor.model is not None
    episode_results: List[Dict[str, Any]] = []
    for _ in range(max(req.episodes, 1)):
        result = executor.run(tasks=None, max_steps=req.max_steps)
        episode_results.append(result)
    # Restore original RL usage
    executor.use_rl = original_use_rl
    metrics = evaluator.evaluate(episode_results)
    agent_type = "rl" if executor.use_rl else "rule"
    return {
        "episodes": req.episodes,
        "agent_type": agent_type,
        "metrics": metrics,
        "results": episode_results,
    }