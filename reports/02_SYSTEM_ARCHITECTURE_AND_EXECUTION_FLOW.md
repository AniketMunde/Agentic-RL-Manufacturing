# 2. System architecture and execution flow

## 2.1 Start with the real-world task

Imagine a factory robot collecting an object at storage and delivering it to assembly. It needs a destination, a map, a way to choose motions and a check that delivery happened. In this repository, that physical story is simplified to a point moving on a square grid. Pickup and delivery happen automatically when the point reaches particular cells. There is no gripper, perception, motor control, item tracking or physical manipulation.

The robot can move one cell up/down/left/right or stay. Static cells are blocked for the episode. Other blocked cells temporarily appear and expire. A* searches the available map for a route. PPO is a neural controller that outputs an action from four observation channels. The environment computes rewards; the controller does not invent them. A successful episode means every environment-generated task was delivered before the horizon.

The natural-language entry is currently a separate semantic demonstration: it produces a list of item/source/destination strings, while the environment samples its own coordinate tasks. Thus changing 'storage' to 'warehouse' does not change where the robot goes.

## 2.2 Dependency diagram: actual local modules

```mermaid
flowchart TD
  CFG[config.yaml] --> TRAIN[rl.train.main]
  CFG --> EVAL[rl.evaluate.main]
  CFG --> API[api.main globals and endpoints]
  TRAIN --> VEC[DummyVecEnv]
  VEC --> ENV[ManufacturingEnv]
  TRAIN --> SB3[Stable-Baselines3 PPO]
  SB3 --> ZIP[models/ppo_manufacturing.zip]
  EVAL --> ZIP
  EVAL --> RB[RuleBasedAgent.run_episode]
  EVAL --> MET[compute_metrics]
  EVAL --> VIS[plot_comparison]
  API --> ORCH[Orchestrator]
  ORCH --> PLAN[PlannerAgent]
  ORCH --> EX[ExecutorAgent]
  ORCH --> EV[EvaluatorAgent]
  ORCH --> REC[RecoveryAgent]
  REC --> PLAN
  REC --> EX
  EX --> STEP[RuleBasedAgent.compute_action]
  EX --> ZIP
  EX --> ENV
  RB --> ENV
  RB --> ASTAR[astar_path]
  STEP --> ASTAR
  STEP --> ENV
  EV --> MET
  UI[Streamlit separate loop] --> PLAN
  UI --> ZIP
  UI --> STEP
  UI --> ENV
```

Arrow semantics are invocation, construction or artifact consumption, not learned communication. `src.rl.__init__` also creates an import dependency from baseline users to training/evaluation/SB3; that incidental dependency is omitted from the conceptual diagram but documented in report 01.

## 2.3 Training workflow

```mermaid
flowchart LR
  CLI[experiments/run_training.py] --> YAML[Load YAML]
  YAML --> ENVS[4 independent ManufacturingEnv instances]
  ENVS --> DV[DummyVecEnv serial stepping]
  DV --> OBS[Batch of four observations]
  OBS --> ACT[Sample PPO actions]
  ACT --> TRANS[Environment steps]
  TRANS --> BUF[Rollout buffer]
  BUF --> GAE[GAE and return targets]
  GAE --> UPDATE[PPO minibatch optimization]
  UPDATE --> ACT
  TRANS --> CB[Callback logs only environment zero]
  UPDATE --> SAVE[Final model save]
  CB --> NPY[NPY and reward curve]
```

`train.main` has one final save, not periodic snapshots. The trained checkpoint metadata records seven complete rollouts of 8,192 transitions, explaining 57,344 recorded timesteps for a 50,000 request. This does not mean a new training run occurred during the audit.

## 2.4 Backend inference and task lifecycle

| Requested narrative step | Current behavior | Status |
| --- | --- | --- |
| Submit manufacturing instruction | FastAPI request contains string `command` | Implemented; direct handler exercised |
| Interpret instruction | Regex matching or optional LLM code path | Regex verified; LLM unverified |
| Generate structured task representation | List of dictionaries with `item/source/destination/priority` | Implemented and verified |
| Initialize environment | API constructs one global object; executor resets on each attempt | Implemented and verified |
| Bind named locations to coordinates | No resolver or task injection exists | Not implemented |
| Select navigation controller | Executor chooses PPO if enabled/model available, otherwise baseline | Implemented; source and direct diagnostics |
| Receive observation | Four float channels from `reset`/`step` | Verified |
| Select action | Deterministic `model.predict` or A* incremental method | Verified; baseline has edge defects |
| Update state and reward | Environment applies blocks, movement, time/collision/task rewards | Verified |
| Update task status | Environment changes pending -> picked -> completed in fixed order | Verified |
| Evaluate outcome | Aggregation after execution, not a live safety monitor | Verified |
| Recover | Same command, fresh random reset, limited retries | Partial recovery; not failure-aware replanning |
| Return results | JSON plan/original episode/metrics/optional recovery | Verified by direct calls |
| Display backend outcome in dashboard | Dashboard does not call this backend pipeline | Not implemented |

```mermaid
sequenceDiagram
  participant User
  participant API
  participant Orchestrator
  participant Planner
  participant Executor
  participant Env
  participant Controller
  participant Evaluator
  User->>API: command, optional use_rl, max_steps
  API->>Orchestrator: run_command(command)
  Orchestrator->>Planner: plan(command)
  Planner-->>Orchestrator: string-valued task dictionaries
  Orchestrator->>Executor: run(tasks=plan)
  Note over Executor,Env: tasks argument is ignored
  Executor->>Env: reset()
  Env-->>Executor: random task scene, observation, info
  loop until terminated, truncated or executor cap
    Executor->>Controller: predict(obs) or compute_action()
    Controller-->>Executor: discrete action
    Executor->>Env: step(action)
    Env-->>Executor: observation, reward, flags, info
  end
  Executor-->>Orchestrator: episode metrics
  Orchestrator->>Evaluator: evaluate([result])
  Evaluator-->>Orchestrator: means and rates
  Orchestrator-->>API: plan, episode, metrics, optional recovery
  API-->>User: JSON
```

Code anchors: `src/agents/orchestrator.py:63-74`, `src/agents/executor_agent.py:135-172`, `src/env/manufacturing_env.py:248-366`.

## 2.5 What each software agent actually does

| Component | Observation/input and decision | State/memory | LLM/tool selection/adaptation |
| --- | --- | --- | --- |
| Planner | Command -> regex task dictionaries; optional LLM JSON | Configuration and optional client; no experience memory | Optional fixed LLM invocation; no autonomous tool choice; no failure-conditioned prompt |
| Executor | Observation for PPO; privileged environment for baseline -> actions | Environment/model references, baseline cached path, per-run totals | Fixed controller selection; no learned high-level decisions |
| Evaluator | Episode dictionaries -> arithmetic statistics | No persistent state | Deterministic aggregation; no safety intervention |
| Recovery | Original command -> repeated plan/execute | Retry budget and component references | No failure input or learned adaptation; new scene on each retry |
| Orchestrator | Command and execution success -> fixed sequence, optional retry | References; no plan history | Rule-based branching; no graph framework or LLM coordination |
| PPO controller | Four-channel grid -> categorical action distribution and value | Learned weights; feedforward, no recurrent hidden state | The single RL agent; no transition-prediction objective |

Four named software agents do not imply four learning agents. A useful description is modular agent-based orchestration around alternative learned/classical navigation controllers. The architecture resembles high-/low-level separation, but the high-level plan is not grounded into the low-level problem. It is not MARL, a VLA model, or implemented hierarchical RL.

```mermaid
flowchart LR
  CMD[Command] --> P[Planner]
  P --> DICT[Structured plan returned]
  DICT -. accepted but unused .-> E[Executor]
  E --> R[Episode result]
  R --> V[Evaluator]
  R --> S{Success?}
  S -- no --> REC[Recovery]
  REC --> P
  REC --> E
  S -- yes --> OUT[Original outcome]
  V --> OUT
```

## 2.6 Failure and recovery boundaries

```mermaid
flowchart TD
  TRY[Executor run] --> END{Successful delivery of all tasks?}
  END -- yes --> RETURN[Return original result]
  END -- no --> ALLOW{Recovery allowed and configured?}
  ALLOW -- no --> RETURN
  ALLOW -- yes --> SAME[Parse same command]
  SAME --> RESET[Executor resets entire scene]
  RESET --> RETRY[Execute random environment tasks]
  RETRY --> SUCCESS{Success?}
  SUCCESS -- yes --> ATTACH[Attach recovered=true result]
  SUCCESS -- no --> BUDGET{Retries left?}
  BUDGET -- yes --> SAME
  BUDGET -- no --> FAIL[Attach recovered=false result]
```

This diagram describes unsuccessful completed runs, not Python exceptions. An exception such as the empty-path crash propagates out of the executor; orchestrator recovery is not an exception handler. A* route replanning inside `run_episode` is a different mechanism from RecoveryAgent retry. Recovery does not aggregate cost into the original metrics and may succeed only because the new sampled problem is easier. Calling this persistent failure recovery would overstate it.

## 2.7 API and dashboard are distinct clients of core classes

```mermaid
flowchart LR
  H[HTTP client] --> A[FastAPI]
  A --> O[Orchestrator plus Executor/Evaluator/Recovery]
  O --> BE[Shared backend environment]
  B[Browser Streamlit controls] --> UI[dashboard.main]
  UI --> P[Parse and display command]
  UI --> LOOP[run_live_episode without command argument]
  LOOP --> FE[New environment each click]
  LOOP --> C[PPO or compute_action]
  C --> FE
  FE --> LOG[Grid, tasks, action log, metrics]
```

The dashboard uses the same observation-producing environment class and a compatible 10x10 checkpoint input. It displays richer privileged state than the PPO sees. Its .03 dynamic probability and default 150-step horizon differ from config .02 and 200. Its final result has no effective-controller field even though action rows have one. Missing model causes a baseline run; incompatible existing model raises a load error. The backend instead catches load failures and silently falls back. These differences can make demonstrations and offline metrics incomparable.

## 2.8 Better architecture without unnecessary LLM complexity (proposed)

Introduce a validated `Scenario` containing robot start, obstacles, task coordinates, task IDs and seed/event schedule. Resolve user station strings using a deterministic station registry. Pass a `TaskPlan` explicitly to reset; reject unknown stations rather than replacing the instruction with random tasks. Define a pure `Controller.act(observation, context)` and one rollout engine used by CLI, API and UI. Return effective controller, checkpoint hash, scenario ID, termination reason, trajectory and every recovery attempt. Make recovery consume a failure record and preserve the same task/scene. A* can replan from actual state, wait for a known temporary block or request a safe alternative goal. None of those improvements requires an LLM.
