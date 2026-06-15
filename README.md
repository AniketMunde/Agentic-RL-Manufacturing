# Agentic Reinforcement Learning Framework for Adaptive Manufacturing Task Planning

## Overview

This project presents a hybrid Agentic AI and Reinforcement Learning framework for autonomous manufacturing task planning and robot navigation in a simulated factory environment.

The system combines:

* Reinforcement Learning (PPO)
* Multi-Agent Orchestration
* Manufacturing Task Planning
* Failure Recovery
* Dynamic Obstacle Avoidance
* Autonomous Decision-Making
* FastAPI Services
* Streamlit Visualization

Unlike traditional RL projects that focus only on navigation, this framework integrates high-level task planning with low-level policy execution, enabling autonomous manufacturing workflows in a custom simulation environment.

The project is designed as a portfolio-grade and research-oriented system aligned with:

* Agentic AI Engineer
* Robotics AI Engineer
* Applied AI Engineer
* Smart Manufacturing AI
* Reinforcement Learning Engineer
* Autonomous Systems Research
* PhD Applications

---

# Key Features

### Agentic AI Workflow

The framework implements multiple autonomous agents:

* Planner Agent
* Executor Agent
* Evaluator Agent
* Recovery Agent

These agents collaborate to convert natural language manufacturing instructions into executable task plans.

---

### Reinforcement Learning Navigation

A PPO policy trained using Stable-Baselines3 performs low-level robot navigation.

Capabilities include:

* Dynamic obstacle avoidance
* Pickup and drop-off execution
* Reward optimization
* Collision minimization
* Autonomous navigation

---

### Manufacturing Simulation

Custom Gymnasium environment featuring:

* 2D manufacturing floor
* Multiple workstations
* Pickup locations
* Drop-off stations
* Dynamic blocked zones
* Static obstacles
* Task priorities
* Failure scenarios
* Recovery mechanisms

---

### Rule-Based Baseline

A deterministic A* path-planning baseline is included to compare against PPO performance.

Metrics include:

* Success Rate
* Average Reward
* Average Steps
* Collision Count
* Task Completion Rate

---

### API and Dashboard

FastAPI backend provides:

* Task Planning API
* Episode Execution API
* Evaluation API
* Metrics API

Streamlit dashboard provides:

* Natural language task input
* Live simulation visualization
* Agent comparison
* Metrics monitoring
* Episode replay

---

# System Architecture

```text
User Instruction
        │
        ▼
Planner Agent
        │
        ▼
Structured Task Plan
        │
        ▼
Executor Agent
        │
        ▼
PPO RL Policy
        │
        ▼
Manufacturing Environment
        │
        ▼
Evaluator Agent
        │
        ▼
Recovery Agent
        │
        ▼
Metrics Dashboard
```

---

# Agent Architecture

## Planner Agent

Responsibilities:

* Parse manufacturing instructions
* Generate structured task plans
* Define task priorities
* Create execution sequences

Example:

Input:

Move item A from storage to assembly station while avoiding blocked zones.

Output:

```json
{
  "item": "A",
  "pickup": "storage",
  "dropoff": "assembly",
  "priority": "high"
}
```

---

## Executor Agent

Responsibilities:

* Execute generated plans
* Interface with RL policy
* Control robot actions
* Manage environment interaction

---

## Evaluator Agent

Responsibilities:

* Track rewards
* Monitor collisions
* Measure efficiency
* Evaluate completion success

---

## Recovery Agent

Responsibilities:

* Detect failures
* Trigger replanning
* Recover from blocked paths
* Retry execution

---

# Environment Design

The custom manufacturing environment includes:

## Entities

Robot

* Random spawn location

Tasks

* Pickup locations
* Drop-off locations
* Priority levels

Obstacles

* Static obstacles
* Dynamic blocked cells

Workstations

* Storage stations
* Assembly stations
* Delivery stations

---

## Action Space

```text
0 → UP
1 → DOWN
2 → LEFT
3 → RIGHT
4 → STAY
```

---

## Observation Space

The agent observes:

* Robot location
* Obstacles
* Dynamic blocked zones
* Pickup locations
* Drop-off stations
* Task status

---

# Reward Function

Positive Rewards:

* Task completion
* Successful delivery
* Efficient navigation
* Recovery from failures

Penalties:

* Collision
* Invalid movement
* Time consumption
* Inefficient routing

---

# Project Structure

```text
agentic-rl-manufacturing/

├── README.md
├── requirements.txt
├── config.yaml

├── src/

│   ├── env/
│   │   └── manufacturing_env.py

│   ├── rl/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── rule_based.py

│   ├── agents/
│   │   ├── planner_agent.py
│   │   ├── executor_agent.py
│   │   ├── evaluator_agent.py
│   │   ├── recovery_agent.py
│   │   └── orchestrator.py

│   ├── api/
│   │   └── main.py

│   ├── dashboard/
│   │   └── dashboard.py

│   └── utils/
│       ├── path_planning.py
│       ├── metrics.py
│       └── visualization.py

├── experiments/
│   ├── run_training.py
│   └── run_evaluation.py

├── models/

├── results/

└── tests/
```

---

# Installation

## Create Virtual Environment

```bash
py -m venv .venv
```

Activate:

```bash
.venv\Scripts\activate
```

---

## Install Dependencies

```bash
py -m pip install -r requirements.txt
```

---

# Training PPO

Train the navigation policy:

```bash
py experiments/run_training.py --config config.yaml
```

Outputs:

```text
models/ppo_manufacturing.zip

results/training_reward_curve.png
```

---

# Evaluation

Compare PPO against the rule-based baseline:

```bash
py experiments/run_evaluation.py \
    --config config.yaml \
    --model models/ppo_manufacturing \
    --episodes 20
```

Generated files:

```text
results/comparison.csv

results/metrics_rl.csv

results/metrics_baseline.csv

results/agent_comparison.png
```

---

# FastAPI Backend

Launch API:

```bash
py -m uvicorn src.api.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

---

# Streamlit Dashboard

Launch dashboard:

```bash
py -m streamlit run src/dashboard/dashboard.py
```

Open:

```text
http://localhost:8501
```

---

# Live Simulation Features

The dashboard visualizes:

```text
🤖 Robot

🤖📦 Robot carrying item

📦 Pickup location

🏭 Drop-off station

⬛ Static obstacle

🟥 Dynamic blocked zone

⬜ Free cell
```

Users can observe:

* Robot movement
* Task execution
* Obstacle avoidance
* Pickup operations
* Delivery operations
* PPO decisions
* Agent behavior

---

# Results and Metrics

The framework tracks:

* Success Rate
* Average Reward
* Average Steps
* Collision Count
* Task Completion Rate

Evaluation outputs are automatically saved for reproducibility and benchmarking.

---

# Current Limitations

Current implementation focuses on simulation-based manufacturing planning.

Not yet included:

* ROS2 integration
* Gazebo integration
* Isaac Sim integration
* Vision-Language-Action models
* Multi-robot coordination
* Real robotic hardware deployment

---

# Future Roadmap

Planned upgrades:

## Agentic AI

* LangGraph integration
* Tool-calling workflows
* Autonomous planning chains

## LLM Planning

* Ollama
* Qwen
* Llama
* OpenAI integration

## Robotics

* ROS2
* Gazebo
* PyBullet
* Isaac Sim

## Research

* Multi-agent manufacturing systems
* Multi-robot coordination
* Hierarchical reinforcement learning
* Vision-language-action planning

---

# Resume Highlights

* Developed a hybrid Agentic AI and Reinforcement Learning framework for autonomous manufacturing task planning and robot navigation.
* Built a custom Gymnasium manufacturing simulator featuring dynamic obstacles, pickup-dropoff workflows, and adaptive failure recovery.
* Implemented multi-agent orchestration using Planner, Executor, Evaluator, and Recovery agents with autonomous decision-making workflows.
* Trained PPO navigation policies and benchmarked against deterministic A* baselines using success rate, collision avoidance, and task completion metrics.

---

# License

This project is intended for educational, research, and portfolio purposes.

Feel free to extend the framework toward robotics, digital twins, autonomous systems, and smart manufacturing applications.
