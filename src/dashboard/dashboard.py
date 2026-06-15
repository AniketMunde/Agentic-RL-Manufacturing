"""Live Streamlit dashboard for Agentic RL Manufacturing simulation."""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List

import streamlit as st

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.env.manufacturing_env import ManufacturingEnv
from src.rl.rule_based import RuleBasedAgent
from src.agents.planner_agent import PlannerAgent

try:
    from stable_baselines3 import PPO
except Exception:
    PPO = None


ACTION_NAMES = {
    0: "UP",
    1: "DOWN",
    2: "LEFT",
    3: "RIGHT",
    4: "STAY",
}


def load_model():
    model_path = os.path.join(PROJECT_ROOT, "models", "ppo_manufacturing.zip")
    if PPO is not None and os.path.exists(model_path):
        return PPO.load(model_path)
    return None


def render_grid_html(env: ManufacturingEnv) -> str:
    """Render current environment state as an emoji grid."""
    grid = [["⬜" for _ in range(env.grid_size)] for _ in range(env.grid_size)]

    for x, y in env.obstacles:
        grid[x][y] = "⬛"

    for x, y in env.dynamic_blocks.keys():
        grid[x][y] = "🟥"

    for task in env.tasks:
        if task.status != "completed":
            dx, dy = task.dropoff
            grid[dx][dy] = "🏭"

    for task in env.tasks:
        if task.status == "pending":
            px, py = task.pickup
            grid[px][py] = "📦"

    rx, ry = env.robot_pos
    current_task = env._get_current_task()

    if current_task and current_task.status == "picked":
        grid[rx][ry] = "🤖📦"
    else:
        grid[rx][ry] = "🤖"

    html = """
    <style>
    table.factory-grid {
        border-collapse: collapse;
        margin-top: 10px;
    }
    table.factory-grid td {
        width: 46px;
        height: 46px;
        text-align: center;
        vertical-align: middle;
        border: 1px solid #ccc;
        font-size: 26px;
        background-color: #f9f9f9;
    }
    </style>
    <table class="factory-grid">
    """

    for row in grid:
        html += "<tr>"
        for cell in row:
            html += f"<td>{cell}</td>"
        html += "</tr>"

    html += "</table>"
    return html


def task_table(env: ManufacturingEnv) -> List[Dict[str, Any]]:
    rows = []
    for i, task in enumerate(env.tasks, start=1):
        rows.append(
            {
                "Task": i,
                "Pickup": task.pickup,
                "Dropoff": task.dropoff,
                "Priority": task.priority,
                "Status": task.status,
            }
        )
    return rows


def run_live_episode(use_rl: bool, max_steps: int, speed: float):
    env = ManufacturingEnv(
        grid_size=10,
        num_obstacles=15,
        num_tasks=3,
        max_steps=max_steps,
        dynamic_block_prob=0.03,
    )

    obs, info = env.reset()

    model = load_model() if use_rl else None
    rule_agent = RuleBasedAgent(env)
    rule_agent.reset()

    grid_box = st.empty()
    metrics_box = st.empty()
    action_box = st.empty()
    task_box = st.empty()

    total_reward = 0.0
    steps = 0
    collisions = 0
    tasks_completed = 0
    done = False
    action_log = []

    grid_box.markdown(render_grid_html(env), unsafe_allow_html=True)
    task_box.dataframe(task_table(env), use_container_width=True)

    while not done and steps < max_steps:
        if use_rl and model is not None:
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
            controller = "PPO RL Agent"
        else:
            action = rule_agent.compute_action()
            controller = "Rule-Based Baseline"

        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += float(reward)
        steps += 1
        done = bool(terminated or truncated)

        if info.get("collision", False):
            collisions += 1
            rule_agent.reset()

        tasks_remaining = info.get("tasks_remaining", len(env.tasks))
        tasks_completed = len(env.tasks) - int(tasks_remaining)

        action_log.append(
            {
                "Step": steps,
                "Controller": controller,
                "Action": ACTION_NAMES[action],
                "Robot Position": env.robot_pos,
                "Reward": round(float(reward), 2),
                "Collision": info.get("collision", False),
            }
        )

        grid_box.markdown(render_grid_html(env), unsafe_allow_html=True)
        task_box.dataframe(task_table(env), use_container_width=True)

        metrics_box.metric("Total Reward", round(total_reward, 2))
        metrics_box.write(
            {
                "steps": steps,
                "collisions": collisions,
                "tasks_completed": tasks_completed,
                "total_tasks": len(env.tasks),
                "success": tasks_completed == len(env.tasks),
            }
        )

        action_box.dataframe(action_log[-15:], use_container_width=True)

        time.sleep(speed)

    return {
        "reward": total_reward,
        "steps": steps,
        "collisions": collisions,
        "tasks_completed": tasks_completed,
        "total_tasks": len(env.tasks),
        "success": tasks_completed == len(env.tasks),
    }


def main():
    st.set_page_config(page_title="Agentic RL Manufacturing Simulator", layout="wide")

    st.title("Agentic RL Manufacturing Live Simulator")

    st.markdown(
        """
        This dashboard shows a live 2D smart factory simulation.

        **Legend:**  
        🤖 Robot | 🤖📦 Robot carrying item | 📦 Pickup | 🏭 Dropoff station | ⬛ Static obstacle | 🟥 Dynamic blocked zone | ⬜ Free cell
        """
    )

    command = st.text_input(
        "Natural Language Task",
        "Move item A from storage to assembly station while avoiding blocked zones.",
    )

    planner = PlannerAgent(use_llm=False)
    plan = planner.plan(command)

    st.subheader("Planner Agent Output")
    st.json(plan)

    col1, col2, col3 = st.columns(3)

    with col1:
        use_rl = st.checkbox("Use PPO RL Agent", value=True)

    with col2:
        max_steps = st.slider("Max Steps", 50, 300, 150)

    with col3:
        speed = st.slider("Animation Speed", 0.05, 1.0, 0.2)

    if st.button("Run Live Simulation"):
        result = run_live_episode(use_rl=use_rl, max_steps=max_steps, speed=speed)

        st.subheader("Final Episode Result")
        st.json(result)


if __name__ == "__main__":
    main()

