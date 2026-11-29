# Comprehensive Technical Report

Agentic Reinforcement Learning Framework for Adaptive Manufacturing Task Planning

Repository audit, autonomous-driving research alignment and BMW PhD interview preparation

29 November 2026 | Local source: ab62bda | Evidence-based analysis; proposed work explicitly labeled.

## Table of contents

- [0. Executive summary and reading guide](#0-executive-summary-and-reading-guide)
- [1. Repository technical audit](#1-repository-technical-audit)
- [2. System architecture and execution flow](#2-system-architecture-and-execution-flow)
- [3. Environment, reinforcement learning and PPO](#3-environment-reinforcement-learning-and-ppo)
- [4. Testing, artifacts and experimental validity](#4-testing-artifacts-and-experimental-validity)
- [5. Autonomous driving alignment, simulation and safety](#5-autonomous-driving-alignment-simulation-and-safety)
- [6. World Models and World Action Models](#6-world-models-and-world-action-models)
- [7. Proposed action-conditioned world-model architecture](#7-proposed-action-conditioned-world-model-architecture)
- [8. Research experimental protocol](#8-research-experimental-protocol)
- [9. BMW PhD interview preparation](#9-bmw-phd-interview-preparation)
- [10. Technical interview questions and model answers](#10-technical-interview-questions-and-model-answers)
- [11. Research and development roadmap](#11-research-and-development-roadmap)
- [12. Limitations, quality assessment and priorities](#12-limitations-quality-assessment-and-priorities)
- [13. Evidence and validation log](#13-evidence-and-validation-log)

The chapters below form one integrated report. Source/module details, mathematical explanations, execution evidence, research protocol and interview answers have distinct roles; cross-references avoid reprinting entire analyses. For a compact speaking-focused version, use the separate interview study guide.


# 0. Executive summary and reading guide

Audit date: 29 November 2026 (Europe/Berlin). Local commit: `ab62bdaacfe5fe227d92769b406758b987884f82`. Scope: the supplied working tree, its four available commits, local ignored artifacts, and selected public research and official simulator documentation. The online repository has a README and five commits; the local checkout has no README. Remote documentation is assessed separately, without fetching or changing the checkout.

## 0.1 Central assessment

This is a small, understandable simulation and software integration project: a single robot in a randomized grid, a Stable-Baselines3 PPO controller, an A* baseline, and sequential Planner/Executor/Evaluator/Recovery wrappers. It is a useful foundation for discussing sequential decision-making and experimental failure. It does not currently demonstrate effective learned navigation, language-grounded task execution, a learned world model, multi-agent reinforcement learning, or autonomous driving capability.

The strongest interview presentation is an honest technical investigation: explain the implemented mechanisms, show why the current PPO policy fails, identify information and evaluation defects, and propose a controlled action-conditioned dynamics experiment. No claim of PPO outperforming A* is supported.

## 0.2 Principal evidence

| Finding | Evidence and implication |
| --- | --- |
| Language does not choose executed tasks | `src/agents/executor_agent.py:105-136` accepts but ignores `tasks`; `ManufacturingEnv.reset` generates random tasks. A controlled diagnostic gave identical tasks/results for two different parsed commands. |
| Observations are partially observable | `src/env/manufacturing_env.py:225-246` merges obstacle types, shows all pending pickups, hides active pickup identity, task priority/order, pending destinations and obstacle lifetimes. Equal observations produced rewards 0.9 and -0.1 for the same action in two states. |
| Original performance strongly favors A* | Existing 20-episode CSVs: PPO success 0%, reward -20, 200 steps; A* success 95%, reward 27.36, 45.9 steps. These were unpaired, unseeded samples. |
| Checkpoint failure reproduced | Loading with the declared older stack raises `ModuleNotFoundError: numpy._core.numeric`. Saved metadata identifies Python 3.13 / NumPy 2.4.4 / SB3 2.8.0 / Torch 2.12.0, unlike requirements. |
| Native checkpoint diagnostic also fails | Matching preinstalled runtime, seeds 0-19 and identical initial scenes: PPO success 0%, reward -120.75, 20.15 collisions/episode; A* success 100%, reward 28.775, 42.25 steps. This is a diagnostic, not a multi-training-seed benchmark. |
| Passing tests miss important failures | Six existing tests passed, zero failed/skipped. Targeted probes reproduced `compute_action` empty-path `IndexError`, zero-retry `UnboundLocalError`, first-environment-only reward logging and an incorrect API controller label. |
| Dashboard is a separate pipeline | `src/dashboard/dashboard.py:114-202` directly runs its own environment/controller loop, without Executor, Orchestrator, Evaluator, Recovery or HTTP calls. |
| Recovery resets the problem | `src/agents/recovery_agent.py:62-69` repeats planning and executor reset; it does not repair the failed scene or condition on failure evidence. |
| No learned dynamics | Learned components are policy/value MLPs. Programmed simulator dynamics are not a learned transition model. |

## 0.3 Status vocabulary

**Implemented and verified** means code inspection plus a named executed check, within its scope. **Implemented but not independently verified** means a path exists but was not exercised, such as remote LLM planning. **Partially implemented** means some mechanism exists but its claimed end-to-end behavior is missing, such as planning to execution. **Documented but not implemented** applies to features in public documentation without a corresponding local path. **Proposed future functionality** applies to every world-model architecture and roadmap in this pack. These categories describe functionality; a reproduced defect is not a passed correctness test.

## 0.4 Read in this order

1. Reports 01-04 establish the repository facts, execution flow, mathematics and observed results.
2. Reports 05-08 build the driving connection, clarify World Action Model terminology and specify an unimplemented research extension.
3. Reports 09-10 provide spoken explanations and 75 interview questions with evidence/concept distinctions.
4. Reports 11-13 give timed plans, scored quality assessment, recommendations and a validation ledger.

`COMPLETE_TECHNICAL_REPORT.md` integrates these chapters. The full PDF is the printable technical reference; `BMW_INTERVIEW_STUDY_GUIDE.pdf` selects the interview and research-preparation material. Machine-readable evidence and repeatable diagnostics live in `reports/evidence/` and `reports/diagnostics/`.

## 0.5 Recommended next step

After approval for application changes, first establish an explicit scenario/task interface, observable active goal and a common seeded evaluator; repair both A* execution paths and expose the effective controller. Preserve the present baseline as a versioned artifact. Then collect transition data and test a compact action-conditioned model against an analytic dynamics baseline. More dashboard polish and an LLM are lower priorities.

No application source, existing result or checkpoint was modified. SHA-256 checks cover all 61 tracked files and seven local artifacts; all 68 are unchanged. No dependencies were installed and no models were trained. Remaining limits are documented: no external LLM call, no browser-based visual dashboard test, no HTTP TestClient test in the native runtime (missing `httpx`), no historical training reproduction, and no real-vehicle validation.


# 1. Repository technical audit

## 1.1 Inventory, scope and history

The functional tree is below. The complete per-file inventory, sizes, imports, class/function names and definition line spans is in `evidence/repository_inventory.json`. The tracked-file list, including already tracked bytecode, is in `evidence/tracked_inventory.txt`. Environment packages are third-party dependencies and were probed for versions rather than treated as application source.

```text
config.yaml                    requirements.txt                 .gitignore
experiments/
  run_training.py              run_evaluation.py
src/
  env/                         __init__.py, manufacturing_env.py
  rl/                          __init__.py, train.py, evaluate.py, rule_based.py
  agents/                      __init__.py, planner_agent.py, executor_agent.py,
                               evaluator_agent.py, recovery_agent.py, orchestrator.py
  api/                         main.py
  dashboard/                   dashboard.py
  utils/                       path_planning.py, metrics.py, visualization.py
  tests/                       test_env.py, test_rl.py, test_agents.py
models/                        ppo_manufacturing.zip (local, ignored)
results/                       3 CSVs, 2 PNGs, training_rewards.npy (local, ignored)
.idea/                         IDE metadata (local, ignored)
.venv/                         Python 3.10 virtual environment, core packages absent
.pytest_cache/                 existing pytest metadata
```

There is no local `README.md`, `LICENSE`, `pyproject.toml`, setup configuration, CI workflow, world-model package, ROS package or top-level `tests/`. Tests actually reside under `src/tests/`. `src`, `src/api`, `src/dashboard` and `src/utils` have no source `__init__.py`; Python namespace imports work from the project root. Existing bytecode includes a root initializer and older environment module names; bytecode is not the current source of truth. No repository `AGENTS.md` was found by the local file search.

Available history contains four commits, all dated 15 June 2026: `fadeba5` initial implementation; `57346ac` removes artifacts/IDE files/bytecode; `b6f9fd4` adds many of them back; `ab62bda` removes models/results and IDE files again and adds the current ignore rules. The final dashboard change is only its final newline. The history offers no incremental algorithm-development record, training-seed ledger or code-generation provenance. Current source is substantially the initial implementation. The remote landing page reports five commits and contains documentation absent locally; the local audit does not assume that a newer remote checkout is identical.

The ignored checkpoint, NPY and two PNG files are byte-identical to their `b6f9fd4` blobs. The three CSVs have identical text after CRLF/LF normalization. This anchors their historical presence, but does not prove their generating command, training correctness or causal connection to every current source line. See `evidence/additional_checks.json`.

## 1.2 Source-level component inventory

Each entry covers purpose, inputs/outputs, dependency, internal logic, integration, error handling, tested scope and improvement. Line references refer to the unchanged local commit.

### 1.2.1 Environment and task schema

`src/env/manufacturing_env.py:49-69`: `Task` is a mutable dataclass with integer-grid pickup/dropoff coordinates, integer priority, and string status. It has no item identifier, named station, schema validation or ownership relation to a natural-language task. Environment-generated tasks use priorities 1-3; the environment sorts them once. There is no task scheduler learned by PPO.

`src/env/manufacturing_env.py:93-163`: construction defines spaces and a private Python `random.Random`; `_generate_obstacles` rejection-samples unique coordinates excluding the robot. `_generate_tasks` chooses non-obstacle, unequal endpoint pairs and sorts descending priority. Tasks may overlap one another; graph connectivity is not checked. Parameter validation is absent: impossible obstacle counts or configurations without enough usable cells can make rejection loops nonterminating. This is a static risk, deliberately not exercised with a hanging input.

`src/env/manufacturing_env.py:165-246`: dynamic blocks use a coordinate-to-lifetime dictionary. The update removes already expired entries, possibly samples one new block, then decrements all remaining lifetimes. `_move_robot` applies one cardinal displacement or stay and reports bounds/occupancy collisions. `_compute_observation` returns four binary float channels. `_get_current_task` exposes the active object to privileged consumers. These functions depend on Python containers, NumPy and Gymnasium and are tightly coupled to the grid/task state.

`src/env/manufacturing_env.py:248-366`: `reset(seed, options)` resets counters, samples the layout/tasks and returns observation plus copied task dictionaries; `options` is unused. `step` asserts action membership, updates blocks before motion, applies penalties and task interactions, computes success/time-limit flags and returns the five-element Gymnasium tuple. Episode totals are accumulated outside the environment. `render` at line 368 prints actual state; unsupported modes raise `NotImplementedError`; `close` at line 401 is a no-op. The constructor does not take Gymnasium's usual `render_mode` keyword. Existing environment testing only checks shape/types. Audit probes verified API, exact event rewards, observation aliasing and timers. Improvements: validated parameters, explicit scenarios, consistent observability, bounded sampling and reachability checks.

### 1.2.2 Reinforcement learning

`src/rl/train.py:36-55`: `RewardTrackerCallback._on_step` reads SB3 callback `rewards` and `dones`, accumulates `rewards[0]`, and commits a return on `dones[0]`. NumPy-array truth ambiguity is fixed, but other environments' episode returns are omitted. A four-environment synthetic callback check confirmed this. Maintain one return accumulator per environment or use Monitor episode records.

`src/rl/train.py:58-72`: `build_envs(config)` produces independent environment instances inside `DummyVecEnv`; four configured environments are stepped serially within one process, not four OS workers. Seeds and Monitor wrappers are absent. The diagnostic verified reset shape `(4,10,10,4)` and four-element reward/done arrays.

`src/rl/train.py:75-119`: `main(config_path)` loads YAML, creates PPO with `MlpPolicy`, forwards learning rate/gamma/GAE lambda, trains, then overwrites fixed model/reward/plot filenames. `algorithm` and `model_name` configuration values do not control algorithm choice or training save path. There is no eval callback, best-model selection, periodic checkpoint, configuration snapshot, resume logic or structured error recovery. This audit did not invoke `main` or train anything. Improve run IDs, versioned manifests and training diagnostics before hyperparameter search.

`src/rl/evaluate.py:37-91`: `build_env`, `evaluate_rl_agent` and `evaluate_baseline` construct an environment, load PPO, run deterministic inference or call the baseline's complete episode loop, and produce per-episode dictionaries. They use the same environment implementation but do not replay the same initial conditions. `evaluate_rl_agent` does not catch model-loading errors. Metric counters initialize properly. Its default for absent `tasks_remaining` would overcount completion, although the current environment always supplies the key. Imported `DummyVecEnv` is unused.

`src/rl/evaluate.py:94-145`: `save_results_csv` creates output directories and writes a list using the first row's fields; empty data causes no write. `main` evaluates PPO then baseline on successive random resets and overwrites all comparison files. It provides no seeds, confidence intervals, trajectory logging or dataset split. We called neither this main entry point nor its write functions. Existing tests do not test PPO or evaluation; the audit independently inspected checkpoint metadata and ran inference in separate reports-only diagnostics.

### 1.2.3 Classical controller and path search

`src/rl/rule_based.py:23-90`: `RuleBasedAgent` keeps a direct environment reference and cached `current_path`. `reset` clears it. `compute_action` chooses the privileged active pickup/dropoff, calls A*, pops a path cell and converts relative position to a discrete action. It handles `None` by staying, but not `[]` for an already-reached target; line 79 raises `IndexError`. Contrary to its comment, a nonempty cached path is not checked for blockage, and the executor does not clear it after collisions. This path is used by Executor and dashboard.

`src/rl/rule_based.py:92-195`: `run_episode` duplicates the controller in a separate local path loop. It correctly stays for both `None` and `[]`, clears after collisions, and checks the next cached cell after stepping. It accumulates actual rewards, steps, collision events and delivery count. It is the path used by offline baseline evaluation and `test_rule_based_agent_runs_episode`, so that test cannot expose `compute_action`'s empty-path crash. A newly spawned block can still appear between observation and movement. Consolidate the two loops behind one tested controller interface.

`src/utils/path_planning.py:17-87`: `astar_path(grid_size,start,goal,obstacles,dynamic_blocks)` merges blocked sets and runs heap-based A* with unit cardinal costs and Manhattan distance. Output excludes start, includes goal, is `[]` if already at goal and `None` if unreachable. Inputs are not validated; no error distinguishes invalid coordinates from disconnected topology. It treats dynamic occupancy as a static snapshot and discards lifetimes. This utility is independently reusable for compatible grid graphs. Audit comparison with BFS on 100 seeded layouts found zero distance mismatches. No claim follows about safe dynamic execution.

### 1.2.4 Orchestration

`src/agents/planner_agent.py:26-94`: `PlannerAgent` stores LLM settings, optional client and no episodic memory. `plan(command)` strips text, returns `[]` for blank/unmatched input, or regex-extracts single-word item/source/destination with priority 1. It does not parse free-form priorities or multiword station names; `assembly station` becomes `assembly`. Optional LangChain calls produce JSON, filtered only for required keys. Types, coordinates and semantic validity are not checked. JSON/iteration errors fall back to regex; the network invocation at line 69 is outside the try block. LLM initialization/call failures can propagate. The optional LLM path was not called. The planner unit test can pass for an empty list because the key assertions are conditional.

`src/agents/executor_agent.py:50-103`: construction stores environment/model/controller choice and a baseline object. RL is enabled only if a model is supplied. `_step_rl` requests deterministic prediction and converts a scalar or one-element NumPy array; multiple actions would fail `.item()`, which is appropriate only for the present single environment. `_step_rule_based` ignores its observation and consults the privileged environment through the baseline.

`src/agents/executor_agent.py:105-172`: `run(tasks,max_steps,render)` resets the environment and baseline, chooses actions, steps until done or the caller's cap, and returns correctly initialized episode metrics. The supplied task list is unused. Errors are not caught, and caller-imposed cutoff is not represented as a truncation reason in the result. No controller identity, seed, elapsed latency or trajectory is returned. Tests check metric-key presence; audit proves instruction invariance and reproduces controller defects. Improve with explicit task injection, effective-controller metadata and one canonical rollout runner.

`src/agents/evaluator_agent.py:16-51`: `EvaluatorAgent.evaluate` is a stateless wrapper over `compute_metrics`; it does not observe live motion or monitor safety. Empty results become zeros. It is broadly reusable with a compatible metric schema, but docstring-required fields omit `total_tasks`, which the metric function needs for the intended denominator. Existing test inputs also omit it and assert only keys, allowing that inconsistency to pass.

`src/agents/recovery_agent.py:27-69`: `RecoveryAgent` stores references/retry budget, not a failure history. `recover(command,max_steps)` reruns the same planner and executor. Reset generates new random scenes. It has no failure argument, target repair, alternate controller decision or use of its evaluator. With `max_retries<=0`, `result` is unbound at line 69; zero was reproduced. Expose observed failure, preserve scenario/task identity and return all attempts before describing recovery as adaptive.

`src/agents/orchestrator.py:25-74`: `run_command` sequentially plans, executes, aggregates one result and optionally adds a recovery result. It does not replace the original metrics after recovery or aggregate total retry cost. Its environment reference is not used to ground the plan. It has no scheduler, graph engine, LLM tool selection, parallel agents or RL coordination. The smoke test confirms keys only. This is agent-based software orchestration and a conceptual hierarchy, not trained hierarchical RL or MARL.

### 1.2.5 API, UI and utilities

`src/api/main.py:39-128`: config loading wraps errors as `RuntimeError`; environment creation extracts a subset of keys. `load_rl_model` silently returns `None` for missing or unloadable checkpoints. Globals instantiate one shared environment, executor and orchestrator at import. `PlannerAgent` receives only `use_llm`; model/API-key config is not passed, so setting that flag alone cannot enable the LLM. An optional SB3 import does not make SB3 truly optional because executor -> `src.rl` eagerly imports training and evaluation modules requiring it.

`src/api/main.py:131-242`: Pydantic request models validate basic types but impose no positive bounds on steps or episode counts. `/health` reports liveness only; `/plan` parses; `/run_episode` temporarily mutates a shared controller flag and invokes orchestration; `/evaluate` runs executor repeatedly without recovery. Restoration lacks `try/finally`. `/evaluate` restores the original flag before computing `agent_type`, producing a reproduced false RL label when `use_rl=False` overrides an RL default. Nonpositive episode counts still run one episode while reporting the requested count. Shared mutable state can race across synchronous FastAPI requests; this is an architectural concurrency risk, not a load-tested incident. No auth, job isolation or model compatibility status exists. Direct handler checks ran; native HTTP TestClient could not run because `httpx` is absent.

`src/dashboard/dashboard.py:35-111`: `load_model` loads a hardcoded checkpoint when present; unlike the API it does not catch deserialization errors. `render_grid_html` reads actual environment state, including future destinations hidden from PPO; task and robot symbols can cover obstacle symbols. `task_table` shows all task attributes. These are real simulator values, not learned perception outputs.

`src/dashboard/dashboard.py:114-249`: `run_live_episode` creates a fresh hardcoded 10x10 scene, 15 obstacles, 3 tasks, dynamic probability .03 and UI-selected horizon (default 150). It uses PPO or `compute_action`, logs actual actions/positions/rewards, and clears the rule path after a collision. No API, orchestrator or recovery call is made. `main` parses and displays a command but passes no plan to this loop. Missing model/import falls back without a prominent alert; action-log rows accurately name the baseline, so it is inaccurate to say every UI label falsely claims PPO. A present but incompatible checkpoint raises instead of falling back. Headless instrumentation verified three real PPO steps and three explicitly labeled fallback steps; graphical browser behavior was not tested.

`src/utils/metrics.py:15-55`: `compute_metrics` maps raw episode dictionaries to mean success, reward, steps, collisions and mean per-episode delivery fraction. It uses permissive defaults, hiding missing fields; `max(1,total_tasks)` avoids division by zero without flagging invalid input. Return types are floats; no dispersion, uncertainty, pickup count, safety exposure or latency is computed. This pure aggregation utility is reusable after schema validation.

`src/utils/visualization.py:20-138`: `plot_training_curve` plots raw episode-indexed returns; `plot_comparison` mixes rates, rewards and counts on one y-axis; `grid_to_image` maps four channels to an RGB PIL raster with robot/dropoff/pickup/obstacle precedence. No uncertainty, per-seed curve or dynamic/static distinction is available in observation images. Functions create directories and overwrite filenames; a bare output filename with no directory can fail `makedirs('')`. PNG artifacts were visually inspected, and they do not show PPO success or convergence. Improve units-separated figures and per-scenario trajectories.

`src/env/__init__.py:8-10`, `src/agents/__init__.py:9-21`, `src/rl/__init__.py:8-12`: re-export public classes and entry points. The RL initializer eagerly imports train/evaluate, creating unnecessary heavy dependency coupling even for baseline users. Initializers contain no independent algorithms or tests.

`experiments/run_training.py:25-43` and `experiments/run_evaluation.py:26-50`: thin argparse adapters insert the correct repository root into `sys.path`, then call re-exported mains. Inputs are config path, model path and episode count; outputs/overwriting are delegated. They have no error isolation or tests. Unlike these wrappers, tests calculate `PROJECT_ROOT` as `src`, one level too shallow; `python -m pytest` from the actual root works, while invocation from another directory is fragile.

`src/tests/test_env.py:15-37`, `src/tests/test_rl.py:17-32`, `src/tests/test_agents.py:23-60`: six smoke tests described in report 04. They do not learn, load PPO or test failure contracts. There is no measured line/branch coverage; passing six tests must not be called comprehensive coverage.

### 1.2.6 Configuration and non-source files

`config.yaml:1-37` specifies a 10x10 grid, 15 obstacles, 3 tasks, horizon 200, dynamic probability .02, PPO request 50,000 timesteps, learning rate .0003, four environments, gamma .99, GAE lambda .95, model name, disabled LLM and one retry. Not all keys are consumed consistently. Unknown keys are ignored in API creation but training/evaluation directly index required environment keys.

`requirements.txt:1-28` pins the old dependency stack, including unused/optional packages such as torchvision and networkx. It is not a lockfile with transitive versions or interpreter constraints. Torch 2.3.1 is not a portable Python 3.13 environment specification. `evidence/runtime_versions.json` records the actual Python 3.10 test environment; the artifact-native stack is recorded separately. `.gitignore:16-18` excludes results/models, and its cache patterns do not untrack the bytecode already in Git. IDE configuration refers to both 3.10 and 3.13 and is not reproducibility evidence. Cache files were inventoried, not decompiled or treated as tests run in this audit.

## 1.3 Public README claim comparison

The [remote README](https://github.com/AniketMunde/Agentic-RL-Manufacturing/blob/main/README.md) was read on the audit date. Its claimed integration is broader than local behavior: instruction execution is disconnected; recovery retries new scenes; PPO navigation is unsuccessful in observed artifacts. The local dashboard has live monitoring, but no saved replay or comparison view, and the API has no separate metrics route. Named station semantics are absent. README output keys also differ from the parser. World-model/VLA/robot deployment claims are not supported; the README itself lists several as future work. These comparisons concern the inspected local snapshot, not an independently fetched remote source revision.

## 1.4 Genuine contribution and reuse boundary

The engineering contribution is assembling a custom simulator, policy training entry point, classical navigation baseline, metric utilities and two demonstration interfaces. The code is small enough to inspect completely and exposes meaningful failure modes. No new RL algorithm, learning theory, predictive model or experimentally established research advance is evidenced.

A* and metric aggregation transfer with little change to compatible inputs. The orchestration interfaces can inspire a reusable controller/evaluator separation. The environment, both baseline loops, observation images, PPO checkpoint and dashboard require task/space redesign for driving. The PPO checkpoint cannot control a different grid size or continuous vehicle state. FastAPI request-scoped state and typed scenario contracts should replace current globals before serious concurrent use.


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


# 3. Environment, reinforcement learning and PPO

## 3.1 First-principles reinforcement learning

A policy is a rule for choosing an action from what the robot observes. During training, the robot tries actions, receives environment-defined rewards and updates its neural network to favor actions associated with better expected future return. PPO does not receive an A* route or task demonstrations. It must discover useful behavior through interaction. The environment knows the programmed physics, but those equations are not learned by the PPO model.

The discounted return from time t is `G_t = sum_{k>=0} gamma^k r_{t+k}`. A positive reward for delivery is valuable only if the agent reaches it; a collision-averse policy can instead learn to wait when discoveries are rare. Good training architecture and hyperparameters cannot compensate for an ambiguous task observation or inadequate exploration.

## 3.2 MDP definition grounded in the implementation

\[
\mathcal{M}=(S,A,P,R,\gamma),\qquad s_0\sim\rho_0.
\]

An appropriate simulator-level state includes `s=(robot_pos, static_obstacles, dynamic_blocks_with_lifetimes, ordered_tasks_with_status/priority/endpoints, current_task_index, step_count)`. Configuration parameters are fixed context. Python RNG state must also be saved to reproduce an exact computational continuation; in the probabilistic formulation, random draws are marginalized into P rather than exposed as observable state.

| Element | Actual definition |
| --- | --- |
| S | Discrete grid positions, finite task records, counters, and integer lifetimes; not the same as the observation tensor |
| A | `Discrete(5)`: 0 up, 1 down, 2 left, 3 right, 4 stay |
| P | Programmed update of lifetimes/spawn, deterministic bounded motion given updated occupancy, automatic interaction with the active task |
| R | Event reward: -0.1 every step, -5 per attempted collision, +1 active pickup, +10 active delivery |
| gamma | .99 in training configuration; not a parameter used by `env.step` |
| rho_0 | Private Python RNG samples robot, unique obstacles and task endpoints/priorities; excludes endpoints from obstacles and final robot location; tasks sorted by priority |
| Terminal | `current_task_index >= len(tasks)` after successful deliveries |
| Truncation | `step_count >= max_steps and not terminated`; configured horizon 200 |

The full simulator is a stochastic, single-controlled-agent, discrete-state/action process. With dynamic probability zero, transitions from a fixed complete state are deterministic, while resets remain randomized. A fully seeded program is computationally reproducible, but that does not make its intended probabilistic task model deterministic to a policy that lacks random outcomes.

There is no physically meaningful continuous state despite the observation's float32 dtype. Its values are binary indicators at discrete coordinates. There are no velocities, orientations, forces or other independently choosing robots. Several software classes do not turn it into multi-agent RL.

## 3.3 Observation and partial observability

`observation_space = Box(0,1,(N,N,4),float32)`; configured `N=10`, so one observation has 400 scalars (1,600 raw bytes). Source: `src/env/manufacturing_env.py:115-120` and `225-246`.

| Channel | Actual contents | Missing or ambiguous information |
| --- | --- | --- |
| 0 | Union of static obstacles and dynamic blocked cells | Type, age and remaining lifetime; transition predictability differs by type |
| 1 | Union of all pending pickup cells | Active pickup identity, priorities, order, multiplicity for duplicate coordinates |
| 2 | Current dropoff only when active task is picked | Pending task destinations and future dropoffs |
| 3 | One robot-position indicator | No velocity needed for present motion, but no explicit task ID or time budget |

Carrying status is **implicitly inferable**: a valid active picked task produces one dropoff cell in channel 2. It is not correct to say carrying is wholly absent. The current dropoff target is therefore available while carrying. Before pickup, several pending pickups are indistinguishable as to which one is actionable. Current task sequence and priorities remain hidden. An all-zero dropoff channel may mean pending tasks or no remaining tasks; task markers/context are needed to distinguish those cases. Episode time remaining is not encoded, even though it affects finite-horizon outcomes.

A concrete diagnostic constructed two scenes with the same robot/obstacles/pickup markers but different task order. Moving right caused reward +0.9 in one and -0.1 in the other. Another equal-observation pair differed only in dynamic lifetime: a block with lifetime 0 was removed before movement, whereas lifetime 2 persisted, producing a collision. Thus a memoryless `pi(a|o)` faces observation aliasing. The correct policy-facing formulation is a POMDP with observation map O(s), or a history-conditioned belief state `b_t(s)=P(s_t=s|o_0,a_0,...,o_t)`.

Recurrent memory or frame stacking can estimate some timers and task context, but cannot recover arbitrary never-observed task priority/order perfectly. An explicit active-goal channel and time budget are simpler initial fixes for a fully observable benchmark. A separate intentionally partially observable task can then test memory scientifically.

## 3.4 Exact transition order and dynamic-block semantics

`src/env/manufacturing_env.py:319-366` performs: validate action -> increment step -> remove expired blocks -> possibly spawn one block -> decrement lifetimes -> attempt robot movement -> subtract time -> process current task -> compute flags/observation/info.

The .02 parameter is **one Bernoulli trial per environment step**, not .02 independently for each grid cell, despite the configuration comment. Over a full 200-step episode there are four expected successful spawn trials before accounting for lack of free cells; this is not a claim of four simultaneously blocked cells. A new block is assigned lifetime 3-6 then immediately decremented. Entries that reach zero remain visible until removal at the start of the next update. There is no moving obstacle, velocity, behavioral intent or persistent obstacle identity.

Spawn excludes static obstacles, robot, existing blocks and pending pickups. It does **not** exclude dropoffs or all task positions, despite the comment. Dynamic occupancy changes before the selected action is executed, so a cell that appeared free when the policy chose an action may become blocked. Snapshot A* cannot guarantee avoidance of that event. Collisions include boundaries, static obstacles and temporary blocks, leave position unchanged, and do not terminate the episode. No failure label distinguishes the collision source. Unreachable static tasks may simply consume the horizon.

Only the current task can be picked/delivered. Pickup is `if`; delivery is `elif`, so one step processes at most one task-stage transition. A later task pickup coinciding with the just-completed dropoff can make the next target already reached; staying should process it, but `compute_action` crashes first. `info` carries step count, collision and remaining deliveries, not total reward or pickups. Calls after termination are not guarded; consumers are responsible for stopping.

## 3.5 Exact reward and incentives

\[
r_t=-0.1-5\mathbf1\{C_t\}+1\mathbf1\{P_t\}+10\mathbf1\{D_t\}.
\]

Here C means attempted invalid motion/collision, P active-task pickup, D active-task delivery. Verified event values are -5.1 for a boundary collision, +0.9 for pickup and +9.9 for delivery. For any rollout, undiscounted total is `-0.1*T - 5*C + pickups + 10*deliveries`; pickup and delivery counts must be tracked separately. The saved failed baseline episode has one delivery, two pickups, 200 steps and zero collisions: `-20+2+10=-8`, consistent with its CSV.

Selected exact source excerpt from `src/env/manufacturing_env.py:329-338`:

```python
new_pos, collision = self._move_robot(action)
if collision:
    # Collision penalty
    reward -= 5.0
else:
    self.robot_pos = new_pos

# Time penalty for each step
reward -= 0.1
```

Successful three-task, collision-free episodes have `33 - .1*T`; 43 steps gives 28.7, matching an existing row. This identity is a useful diagnostic, not a learned result.

| Objective | Incentive actually present |
| --- | --- |
| Pickup and delivery | Explicit +1/+10, but only active task |
| Efficiency and completion time | Negative cost per step plus discounting; no distance-to-goal shaping |
| Collision avoidance | Large -5 per event; soft tradeoff, no action constraint |
| Priority | Fixed sorted order; no priority-weighted reward or learned task choice |
| Recovery | No recovery bonus, failure-specific shaping or adaptation objective |
| Shortest paths | Indirect pressure when comparing otherwise equal successful trajectories; no explicit shortest-path target |

Waiting through 200 steps yields -20 with no progress. A successful path is better undiscounted, but under partial observation and unsuccessful exploration, waiting can be preferable to many costly collisions. This is a plausible incentive explanation, not proof of the training cause. Sparse goal signals, hidden active goals, zero entropy bonus and small training budget are competing explanations that require ablations.

Repeated pickup harvesting is prevented for a valid task by its monotone status. Overlapping endpoints still need tests. There is no explicit incentive to exploit early failure termination because collisions do not terminate. Success ends future time penalties, intentionally favoring completion. A collision can remain rational under a soft expected-return objective if its cost buys enough progress; no formal safety guarantee follows. Penalizing time alone does not account for energy, comfort, risk exposure, traffic law or emergency behavior.

## 3.6 Actual PPO architecture and preprocessing

`src/rl/train.py:85-92` selects SB3 `MlpPolicy`. The loaded checkpoint confirms a `FlattenExtractor`: `(10,10,4)` is flattened to 400 features, not processed by a CNN. The channels are binary float observations; SB3's image normalization condition does not divide this non-uint8 0-1 Box by 255. There is no VecNormalize, visual encoder, pretraining, recurrence or learned latent dynamics model.

The actor and critic have separate MLP branches: `400 -> 64 -> Tanh -> 64 -> Tanh`. Actor head is `64 -> 5` categorical logits; critic head is `64 -> 1`. Total trainable parameters: 60,038. Inference `deterministic=True` chooses the most likely discrete action. Training samples from the action distribution for exploration. Shared FlattenExtractor has no learned parameters; these actor/critic features should not be called a learned predictive state.

The checkpoint inspection provides direct evidence of this architecture and optimizer rather than relying solely on current library defaults: `evidence/checkpoint_loaded.json` and `evidence/checkpoint_archive.json`.

## 3.7 Hyperparameter ledger

| Setting | Value | Evidence/source of value |
| --- | --- | --- |
| Policy | MlpPolicy | Explicit training source; loaded ActorCriticPolicy |
| Requested total steps | 50,000 | `config.yaml:17`, checkpoint `_total_timesteps` |
| Actual saved steps | 57,344 | Loaded `num_timesteps`; no retraining in audit |
| Environments | 4 | Configuration and saved checkpoint |
| Rollout length per environment | 2,048 | Saved checkpoint; unspecified in constructor |
| Transitions per rollout | 8,192 | 4 x 2,048 |
| Epochs per rollout | 10 | Saved checkpoint |
| Batch size | 64 | Saved checkpoint; 128 batches per full epoch |
| Learning rate | .0003, constant | Source and loaded optimizer |
| gamma / GAE lambda | .99 / .95 | Config/source/checkpoint |
| Policy clip epsilon | .2 | Loaded clip schedule at progress 1 |
| Advantage normalization | True | Archive metadata |
| Entropy coefficient | 0 | Saved checkpoint; stochastic action sampling still exists |
| Value loss coefficient | .5 | Saved checkpoint |
| Value clipping | None | Saved checkpoint |
| Max gradient norm | .5 | Saved checkpoint |
| Target KL | None | Saved checkpoint; no target-KL stopping configured |
| Optimizer | Adam, betas (.9,.999), epsilon 1e-5, weight decay 0 | Loaded optimizer |
| Seed | None | Saved metadata; training code supplies none |
| Device | CPU in original artifact metadata | Loaded on CPU during diagnostics |
| Model saving | Final fixed filename | Training lines 101-104; no best-model selection |

`ceil(50000/8192)=7` full rollouts gives `7*8192=57344`. Ten epochs per rollout implies 70 PPO training epochs in `_n_updates`; this counter is not 70 environment episodes or necessarily 70 optimizer steps. There are 1,280 minibatches per rollout if all ten epochs run, but actual historical execution logs are unavailable.

The [versioned SB3 documentation](https://stable-baselines3.readthedocs.io/en/v2.3.2/modules/ppo.html) is a reference for the pinned implementation. The checkpoint was actually saved by SB3 2.8.0. Archive evidence takes precedence for historical settings; we do not equate the two runtime versions.

## 3.8 Policy gradients and the clipped objective

The policy-gradient idea is to increase the log probability of actions with above-baseline return:

\[
\nabla_\theta J\approx\mathbb{E}[\nabla_\theta\log\pi_\theta(a_t|o_t)\widehat A_t].
\]

The critic estimates `V_phi(o_t)`, the expected discounted return under the current policy. Advantage means how much better an action performed than that baseline; it is not an immediate reward or an exact causal effect. A baseline independent of the selected action reduces variance without changing the ideal expected policy gradient. Approximation, bootstrapping and finite data introduce practical error.

\[
r_t(\theta)=\frac{\pi_\theta(a_t|o_t)}{\pi_{\theta_{old}}(a_t|o_t)},
\quad
L^{CLIP}=\mathbb{E}_t\left[\min\{r_t\widehat A_t,
\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\widehat A_t\}\right].
\]

The ratio r here is an importance ratio, **not environment reward**. `theta_old` produced the rollout; `theta` is being optimized; the expectation is the empirical average of sampled rollout timesteps; epsilon is .2. For positive advantage, growing the selected action probability beyond 1.2 times its old value stops improving this surrogate. For negative advantage, making its ratio smaller than .8 stops improving the objective. The `min` chooses the pessimistic branch for either sign. For A=2 and ratio=1.4, unclipped contribution is 2.8 and clipped is 2.4, so 2.4 is used. For A=-2 and ratio=.6, values are -1.2 and -1.6, so -1.6 is used.

Clipping discourages some large changes, but it does not strictly enforce a KL bound or a safety constraint. Changes in other actions and repeated gradient steps can still move the policy substantially. PPO's clipped surrogate is described by [Schulman et al. (2017)](https://arxiv.org/abs/1707.06347); the mathematical examples here are derived explanations, not reported experiments.

SB3 minimizes approximately `-L_clip + .5*L_value - 0*entropy`. Value loss is the mean squared difference between return targets and critic predictions; gradients are clipped to norm .5. PPO reuses one on-policy rollout for ten minibatch epochs, then collects fresh data. It does not use a long-lived off-policy replay buffer.

## 3.9 TD learning, GAE and timeout handling

\[
\delta_t=r_t+\gamma(1-d_t)V(o_{t+1})-V(o_t),\qquad
\widehat A_t=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}.
\]

TD error compares immediate reward plus bootstrapped next value with current value. GAE combines multi-step TD residuals: lambda near zero favors lower-variance, more bootstrapped estimates; lambda near one approaches longer-return estimates with more variance. Critic target is `A_hat + V_old`. Formula masks must respect actual terminal boundaries and rollout ends; this simplified d is true terminal, with special treatment for time limits.

In inspected SB3 2.3.2 `collect_rollouts`, a timeout with `TimeLimit.truncated` and `terminal_observation` adds a critic bootstrap to the sampled reward before return calculation. DummyVecEnv auto-resets finished environments and returns the next initial observation while retaining terminal information in `info`. Mixing Gymnasium's five-value raw step API with SB3 VecEnv's four-value API would therefore be wrong. Callback logged raw episode rewards should remain separate from bootstrap-adjusted learning targets. See `evidence/sb3_rollout_source.txt`; the GAE method is grounded in [Schulman et al.](https://arxiv.org/abs/1506.02438).

## 3.10 Exploration, stability, efficiency and generalization

On-policy learning follows data from the current/just-collected behavior policy; off-policy methods can learn from other behavior distributions if their update is designed for it. PPO is model-free: it estimates policy/value, not next states. Model-based learning fits or uses a transition model to evaluate future actions. Training in a simulator does not turn PPO into model-based RL.

PPO is a defensible educational choice: a mature implementation, discrete-action support, actor/critic visibility and broadly stable updates. It was not shown to be the best choice. Hidden target information, fixed-size flattened maps, missing seed control, no entropy bonus and only 57k transitions are important confounders. Possible improvements require controlled tests: explicit goal representation, successful exploration/curriculum, task-aware features, meaningful diagnostic logging and perhaps imitation initialization. These are proposed, not performed.

Training stability is not the same as successful task learning. A stable waiting policy can have consistently poor returns. Sample efficiency should be measured against environment interactions and wall time, not inferred from algorithm reputation. Generalization requires held-out layouts/task rules/dynamics with multiple trained seeds; current resampling from the same generator is only in-distribution evaluation.

## 3.11 Alternative methods: conceptual, not implemented

| Method | Mechanism and fit | Limitation in this task |
| --- | --- | --- |
| DQN | Learns Q(o,a), discrete argmax actions, replay and target network; plausible sample-reuse baseline | Same observation aliasing and exploration difficulty; no guarantee of outperforming PPO |
| SAC | Off-policy stochastic actor with entropy objective; standard SB3 implementation for continuous actions | Present action space is discrete; discrete SAC would require a different implementation |
| TD3 | Deterministic continuous actor, twin critics, delayed updates | Designed for continuous controls, unsuitable as a direct drop-in for five discrete moves |
| A2C | On-policy actor-critic, simpler single-update-style rollout optimization | Potentially less reuse/stability; still no dynamics model or task disambiguation |
| MPC | Repeated finite-horizon prediction/optimization using a specified dynamics model | Needs dynamics/uncertainty/cost design; known grid physics can make analytic MPC strong |
| Model-based RL | Learned dynamics plus planning or policy learning in imagination | Model bias, coverage and compounding error can outweigh sample-efficiency gains |
| Imitation learning | Fit behavior from A* demonstrations; useful warm start | Copies expert limits, distribution shift from expert states, no inherent safety guarantee |
| A* | Searches known grid topology with explicit target; no training | Snapshot dynamics and privileged goal information make comparison asymmetric |

## 3.12 A* deep dive and the necessity question

`f(n)=g(n)+h(n)`: g is path length from start; h is Manhattan distance to goal. Cardinal moves have cost one, so Manhattan distance never overestimates a static-grid shortest path and is consistent. With correct search bookkeeping and nonnegative costs this supports shortest-path optimality for a reachable static target. Obstacles lengthen routes and do not invalidate the lower bound. The actual search was checked against BFS in 100 small randomized layouts.

For a grid with V=N^2 and E at most 4V, a heap-based search is commonly analyzed near `O((V+E) log V)` with `O(V)` bookkeeping, subject to duplicate entries and implementation details; this implementation does not discard stale heap entries explicitly. General tree-search A* can require exponential time/memory in path depth. Path `pop(0)` adds linear list-shift work per move. At N=10, these costs are small compared with training a policy.

A* optimizes one current target on a frozen occupancy snapshot. It does not optimize global task ordering, uncertain future occupancy or a time-expanded graph. Unreachable targets return `None`; both baseline interfaces wait, but only `run_episode` correctly handles an already-reached goal. Dynamic failures need replanning from actual state, not blindly consuming stale waypoints.

Why RL if A* solves it? For the present known, small grid, there is no demonstrated necessity or empirical advantage. A* is more interpretable, needs no training and succeeds much more often in observed samples. PPO can offer fast fixed-cost inference after training, but search on 100 cells is already cheap. Research justification must introduce a problem A* does not directly model: hidden state, stochastic motion, interactive agents, unknown dynamics or long-horizon risk tradeoffs, and compare against stronger classical alternatives including temporal planning. Merely adding random blocked cells does not establish an RL advantage. Both approaches need explicit safety mechanisms for anything beyond a toy benchmark.


# 4. Testing, artifacts and experimental validity

## 4.1 Existing test inventory and observed outcome

The exact executed test command was:

```powershell
& 'C:\Users\admin\AppData\Local\Programs\Python\Python310\python.exe' -B -m pytest src/tests -q -p no:cacheprovider --junitxml=reports/evidence/pytest.xml
```

Observed result: **6 passed, 0 failed, 0 skipped, 14 warnings in 13.03 seconds**; subprocess exit code 0. Warnings concern LangChain import deprecation and matplotlib/pyparsing deprecations. This does not validate the newer checkpoint stack. `-B` / `PYTHONDONTWRITEBYTECODE=1` and disabling pytest cache prevented changes to tracked bytecode and existing cache outputs.

| Test | Actual assertion scope | Missing behavioral assertion |
| --- | --- | --- |
| `test_env.py:15`, reset/step | Shapes, tuple element types, info dictionary | Seed reproducibility, rewards, collisions, completion, timeout, valid generation |
| `test_rl.py:17`, baseline episode | Metric keys and numeric/bool types | Success, path optimality, `compute_action`, PPO load/inference |
| `test_agents.py:23`, planner | List type and keys only if list nonempty | Nonempty expected plan, exact parsed fields, grounding |
| `test_agents.py:33`, executor | Three metric keys | Plan controls tasks, counters correct, collision recovery |
| `test_agents.py:41`, evaluator | Two output keys | Correct values/denominators; inputs omit `total_tasks` |
| `test_agents.py:51`, orchestrator | Plan/result/metric keys | Same-task recovery, cost accounting, success |

Six smoke tests are useful but weak assurance. No test exercises learning, the model artifact, API, dashboard, unreachable-target behavior or runtime errors. No numerical coverage percentage was measured.

## 4.2 Diagnostic outcomes

| Check | Observed result | Interpretation |
| --- | --- | --- |
| SB3 `check_env` | Completed under pinned and artifact-native stacks, image-shape/dtype/bounds warnings | Five-value step and two-value reset work; generic CNN warnings do not invalidate MLP observations |
| Vectorized reset/step | `(4,10,10,4)` observations, `(4,)` rewards/dones | Four environment instances work in serial DummyVecEnv |
| Exact reward events | Collision -5.1, pickup .9, delivery 9.9; termination on delivery | Environment event-accounting verified in controlled state |
| Equal observations, hidden active task | Same action, rewards .9 versus -.1 | Constructive counterexample to observation-level Markov sufficiency |
| Equal observations, different block timer | Same action, collision false versus true | Hidden lifetime affects next transition |
| Instruction invariance | Distinct parsed plans, identical seeded task coordinates and episode metrics | Plan is not bound to execution |
| Already-at-goal `compute_action` | `IndexError: pop from empty list` at `rule_based.py:79` | Current incremental baseline has an unhandled empty path |
| Unreachable A* target | `None` returned | Search contract works; controller should wait/report unreachable |
| Cached path after collision | Cache continues being consumed, second action remains right into known block | Executor path differs from offline baseline recovery |
| Four-environment callback | Other three envs terminate; no return logged; env zero later logs only 3 | Array truth guard fixed; multi-environment tracking incomplete |
| Zero recovery retries | `UnboundLocalError` at `recovery_agent.py:69` | Retry budget requires validation and defined exhausted result |
| A* vs BFS | 100 layouts, seed 429, zero distance mismatches | Limited static-grid optimality validation, not dynamic safety |
| Pinned checkpoint load | `ModuleNotFoundError: numpy._core.numeric` | Saved NumPy 2 serialization incompatible with the old runtime |
| Native checkpoint load | Success; architecture/optimizer extracted | Checkpoint can be used on matching preinstalled stack |
| Native HTTP TestClient | Blocked before request: missing `httpx` | No HTTP transport test is claimed |
| Native direct API handlers | Health/plan/run work; two-step run returns initial failure plus retry failure | Python handler/orchestration validation only |
| `/evaluate` controller metadata with spy | `use_rl=False` observed during call; returned `agent_type='rl'` | Reporting defect independently reproduced; spy metrics are synthetic |
| `/evaluate` episodes=0 with spy | One result returned while response says zero episodes | Missing request-bound validation; synthetic controller used |
| Dashboard instrumentation | Real PPO STAY actions logged; forced missing model uses labeled rule actions | Computation loop works headlessly; browser appearance/session behavior not tested |
| Preservation | 68 hashes unchanged | Application source, tracked files and seven artifacts preserved |

Diagnostics intentionally trigger errors; these are **reproduced product failures**, not existing pytest failures. `diagnostic_checks.json` records completion/exception for each probe; `additional_checks.json` contains API/BFS/timer/history follow-ups. Some tests set in-memory state or replace UI sinks/handler runners. Such instrumentation does not modify application source and is explicitly distinguished from real inference results.

## 4.3 Gymnasium and episode accounting

Current raw environment consumers correctly use `obs, info = env.reset()` and the five-value step tuple. SB3 VecEnv reset instead returns observations only and its step returns `(obs,rewards,dones,infos)`. The training callback uses `if dones is not None and bool(dones[0])`, avoiding NumPy ambiguity from `if dones and dones[0]`. It still logs only index zero.

Environment reset clears step count, task index and dynamic blocks and samples new task records. Executor, offline baseline, evaluation and dashboard each initialize reward/steps/collisions/deliveries and update them from actual step returns. Delivery count is inferred from `tasks_remaining`, not pickup count. This is consistent for present info fields. Success is delivery completion, not return sign or absence of collisions.

There are multiple horizons: environment config 200; executor/endpoint argument default 500 can only shorten it when below 200; dashboard constructs its environment with the UI value (default 150). Executor-level early stopping does not report `truncated=True` or reason, so consumers cannot distinguish caller cutoff from environment timeout from its returned dictionary alone. Recovery returns separate attempt metrics while leaving original summary metrics unchanged.

## 4.4 Artifact inventory and integrity

All seven requested artifacts are present locally. They are excluded by `.gitignore`, absent from HEAD's tracked model/result tree and present in earlier commits. None was overwritten. Sizes and SHA-256 values are in preservation manifests.

| Artifact | Inspected content |
| --- | --- |
| `models/ppo_manufacturing.zip`, 770,839 bytes | ZIP members, JSON metadata, system info, loaded CPU policy/optimizer and inference |
| `results/comparison.csv`, 182 bytes | Aggregated PPO/baseline metrics |
| `results/metrics_rl.csv`, 801 bytes | 20 PPO episode rows |
| `results/metrics_baseline.csv`, 735 bytes | 20 baseline episode rows |
| `results/agent_comparison.png`, 25,114 bytes | Visually inspected mixed-scale bar chart; agrees qualitatively with CSV |
| `results/training_reward_curve.png`, 50,114 bytes | Visually inspected noisy negative returns; no convergence established |
| `results/training_rewards.npy`, 696 bytes | Read with `allow_pickle=False`, float64 array of 71 returns |

The trained artifact metadata says Python 3.13.13, SB3 2.8.0, Torch 2.12.0+cpu, NumPy 2.4.4, Gymnasium 1.2.3 and Cloudpickle 3.1.2. Requirements pin Python-package versions corresponding to NumPy 1.26.4, SB3 2.3.2, Torch 2.3.1 and Gymnasium .29.1. Requirements do not pin Python itself. The dedicated `.venv` has none of these application dependencies; the preinstalled base Python 3.10 supplies the pinned core stack. A separate preinstalled Python 3.13 matches the checkpoint. No package installation or compatibility monkeypatch was used to force deserialization.

## 4.5 Existing CSV results, recomputed

| Metric | PPO, n=20 | A*, n=20 |
| --- | --- | --- |
| Episode success | 0/20 = 0% | 19/20 = 95% |
| Average reward | -20.0000 | 27.3600 |
| Average steps | 200.0 | 45.9 |
| Average collisions | 0.0 | 0.0 |
| Delivery fraction | 0% | 96.6667% |

All saved PPO rows have identical values: no deliveries, no collisions and the full horizon. These values are compatible with waiting; they do **not** prove action selection without trajectories. The new diagnostic directly measures actions. For A*, 19 episodes completed all three deliveries and one completed one delivery in 200 steps (reward -8). The CSV cannot establish whether that failure was due to unreachable tasks, transient blocks, code behavior or another cause.

The training-return array has mean -180.3803, population standard deviation 63.6510, minimum approximately -400 and maximum approximately -55. First 20 mean is -189.35; last 20 mean is -153.70. This is descriptive evidence of less negative returns in one selected window, not statistical convergence or successful navigation. The plot's final return is approximately -200. The callback samples one environment's completed episodes, lacks seed identity and records no success/collision breakdown. A mixture of reduced collisions and persistent no-progress behavior could explain improvement; training logs do not resolve it.

The comparison plot uses one axis for rates and counts, hiding small rates next to 200 steps. It is unsuitable as the only scientific summary. The NPY file supplies no timestep index, run configuration or policy checkpoint association other than directory/history context.

![Figure 4.1. Existing comparison artifact, unchanged. Mixed units obscure rate differences; use the CSV table for exact values.](../results/agent_comparison.png)

![Figure 4.2. Existing training curve, unchanged. Noisy negative returns from the first vector slot do not establish successful convergence.](../results/training_reward_curve.png)

## 4.6 New read-only checkpoint diagnostic

To verify inference independently, `audit_repository.py --native` ran the existing PPO and unmodified `RuleBasedAgent.run_episode` on 20 constructor seeds, 0-19. Each policy starts a separately constructed environment with the same seed and config. All 20 initial robot/obstacle/task records matched exactly. Outputs are in `reports/evidence/seeded_checkpoint_diagnostic.json`.

| Metric | PPO | A* |
| --- | --- | --- |
| Success | 0/20 | 20/20 |
| Average reward | -120.75 | 28.775 |
| Average steps | 200 | 42.25 |
| Average collisions | 20.15 | 0 |
| Delivery fraction | 0 | 1 |

Of 4,000 PPO actions, 3,588 were stay, 408 left and 4 right; none were up/down. Seeds 4 and 11 produced 200 collision attempts each; seed 18 produced three. Thus this checkpoint can both stall and repeatedly collide. Different summary values from the old CSV are expected with different, previously unrecorded scenes; these diagnostic numbers must not replace or be merged into the saved experiment.

Limits: one trained policy, 20 scenes, deterministic inference, known generator, no held-out split guarantee and no timing benchmark. Dynamic spawn candidates depend on robot/task state, so equal seeds do not ensure identical realized events after policies diverge. This is stronger initial-condition control than the original evaluator, but still not the pre-generated exogenous scenario protocol proposed in report 08. It supports a narrow conclusion: this saved controller is unsuccessful on these tested scenes. It does not estimate all possible PPO performance or prove that reward design alone caused failure.

## 4.7 Fairness and scientific threats

Original PPO and A* share grid size, generator parameters, reward code and environment horizon, but `evaluate.main` runs PPO first and baseline afterward on independent unseeded resets. Identical layouts, tasks and dynamic realizations are not established. A* reads the true active task, its destination, environment status and exact occupancy directly. PPO sees a compressed observation lacking active pickup identity, so information access is unequal. It is reasonable to keep a privileged oracle comparison, but it must be labeled and accompanied by equal-information baselines.

No training/evaluation seed list or held-out layout bank exists. There is no evidence of training on evaluation episodes, but no separation mechanism proves otherwise. Selection of the saved checkpoint is undocumented. No multiple training runs, uncertainty bounds, ablations, difficulty stratification, runtime comparison or trajectory review exist. An absence of collisions paired with universal failure is not successful navigation or useful safety.

These artifacts do not support a claim that PPO outperforms A*. They show the opposite on the recorded samples. They also do not establish a general theorem that A* dominates RL in all dynamic tasks. A fair study needs a well-posed observable task, fixed scenario records, common information interfaces, multiple trained seeds, frozen test selection, confidence intervals and negative-result reporting.

## 4.8 Missing validation to prioritize after approval

Add deterministic tests of active-goal observation, valid and invalid task injection, exact reward identities, task overlap, no-path versus already-at-target handling in **both** controller entry points, dynamic expiry/spawn, truncation reasons and reset reproducibility. Add checkpoint compatibility/model provenance checks, callback tests for all vector slots, API controller identity and restoration under exceptions, request isolation and dashboard/backend rollout equivalence. Use real integration cases that catch these failures rather than tests that merely mirror dictionary construction.

No training/evaluation main was run because both overwrite fixed application outputs. Optional LLM/network planning and concurrent API load testing were outside lightweight validation. The native HTTP test is blocked by `httpx`; direct handler coverage is useful but does not close that gap.


# 5. Autonomous driving alignment, simulation and safety

## 5.1 A modern driving stack: conceptual architecture

Driving starts with uncertain measurements, not a perfectly labeled grid. Cameras give texture, semantics and image geometry; LiDAR provides sampled 3D range geometry; radar provides range and radial velocity with different resolution/noise characteristics. No single modality is sufficient in every condition. Sensor fusion requires extrinsic/intrinsic calibration, synchronized timestamps, coordinate transforms and uncertainty-aware association. This repository has none of these sensor or calibration layers.

Perception detects vehicles, pedestrians, road boundaries, lanes, signals and obstacles. Tracking associates detections over time and estimates velocities, headings and uncertainty. Localization combines vehicle motion, inertial/GNSS information and map/scene matching to estimate ego pose. Mapping represents drivable space, connectivity, lane topology and rules. Occupancy can represent free/occupied/unknown space with probabilities; a binary blocked-cell mask is only a much simpler analogue.

Prediction estimates other agents' possible future motion conditioned on history, context and potentially ego actions. Several futures can be plausible: a pedestrian may wait or cross. Route planning selects a road/lane-level journey. Behavior planning chooses maneuvers such as yield, follow, merge or stop. Motion planning turns those decisions into collision-avoiding, dynamically feasible trajectories. Trajectory generation assigns positions/headings/speeds over time. Vehicle control tracks the trajectory with steering, throttle and braking while respecting actuator and stability limits.

Safety monitoring checks constraints and operating conditions independently of nominal objectives, detects degraded sensing or distribution shift, and can invoke emergency braking or minimum-risk behavior. Closed-loop evaluation feeds the chosen actions back into simulation so that altered ego behavior changes subsequent observations/interactions. Evaluating prediction alone on logged data cannot establish the safety of a controller's resulting trajectories.

```mermaid
flowchart LR
  S[Camera LiDAR radar IMU GNSS] --> F[Calibration synchronization fusion]
  F --> P[Perception and tracking]
  F --> L[Localization]
  L --> M[Map and route context]
  P --> O[Occupancy and actor state]
  O --> PR[Multimodal behavior prediction]
  M --> B[Behavior planning]
  PR --> B
  B --> T[Motion and trajectory planning]
  T --> C[Steering and acceleration control]
  C --> W[Vehicle and interacting world]
  W --> S
  O --> SAFE[Runtime safety monitor]
  T --> SAFE
  SAFE --> C
```

This is a conceptual decomposition, not a description of BMW's internal implementation or a claim that every deployed stack uses these exact modules. A public research example integrating tasks around planning is *Planning-oriented Autonomous Driving* (UniAD; Hu et al., 2023 publication, 2022 preprint), [official paper record](https://arxiv.org/abs/2212.10156). Report 06 supplies verified paper metadata and relevance.

## 5.2 Modular versus end-to-end learning

Modular systems pass explicit representations between perception, prediction, planning and control, enabling local debugging and clear contracts. Errors and distribution assumptions can accumulate across interfaces. End-to-end learned systems optimize larger parts of the sensor-to-action or sensor-to-trajectory mapping jointly, sometimes retaining interpretable intermediate supervision and an external safety/controller layer. 'End-to-end' does not mean maps, rules, prediction, auxiliary losses or monitoring are necessarily absent.

Imitation learning fits expert actions or trajectories. RL optimizes a sequential objective through interaction or suitable offline methods. A learned world model predicts future state/observations, enabling action evaluation, synthetic data, policy training in imagination or uncertainty estimates. A VLA policy conditions actions on vision and language; it need not model future dynamics. These mechanisms can coexist, but each requires evidence of its own inputs, outputs and training objective. A* remains relevant for discrete route/path search, while continuous motion planning and control require dynamics and time.

## 5.3 Manufacturing-to-driving mapping with limits

| Current element | Driving analogue and genuinely transferable idea | Required redesign, extra information and missing constraints |
| --- | --- | --- |
| Virtual robot | Ego agent, action-state feedback | Finite vehicle footprint, heading, velocity, dynamics, braking capability |
| Factory grid | Occupancy/map discretization | Metric scale, road topology, unknown space, localization error and temporal occupancy |
| Static obstacles | Infrastructure/boundaries | Road geometry, curbs, lane legality, traversability and collision geometry |
| Dynamic blocked cells | Changing occupancy | Other actors need velocity, acceleration, intent, interaction and multimodal motion; blocks merely appear/expire |
| Pickup/dropoff | Goal-directed navigation | Route/goal region, mission semantics, lawful stopping; no literal transfer of automatic pickup |
| PPO navigation policy | Observation-to-action controller | Rebuild observation/action schema and network; present checkpoint is not transferable vehicle control |
| A* planner | Graph search for routes or discretized paths | Vehicle feasibility, time, actor predictions and traffic rules; grid shortest path is insufficient |
| Planner component | High-level behavior interface | Must ground instructions, represent road context and choose maneuvers; current regex does none of this |
| Executor | Closed-loop motion execution abstraction | Time-indexed trajectories, controller feedback, latency, actuator constraints |
| Evaluator | Performance monitoring interface | Live safety checks, exposure normalization, rule/comfort/near-miss metrics; current means are post hoc |
| Recovery | Replanning/fallback concept | Preserve task/state, diagnose failure, minimum-risk action; fresh random reset is not road recovery |
| Environment state | Scene state representation | Tracked actors, uncertainty, signal state, map/pose alignment, sensor history |
| Episode reward | Sequential objective design | Separate safety constraints and progress/comfort metrics; scalar penalty is inadequate assurance |
| Task priority | Maneuver/mission priority analogy | Right-of-way is a rule/interaction relation, not a random integer sort |

The strongest transfer is the experimental loop: define state/actions/rewards, compare policies with classical planning, inspect failures and evaluate closed-loop effects. The geometric and behavioral realism must be rebuilt. The current project is a foundational simulation exercise with indirect domain relevance, not a miniature validated autonomous driving stack.

## 5.4 Safety beyond grid collisions

A car cannot stop instantaneously, move sideways one cell or reverse heading without dynamics. Safe behavior includes obeying signals/right-of-way, maintaining following distance, anticipating occlusions and other agents' responses, bounding acceleration/steering and preserving options for emergency stopping. A trajectory with no collision can still run a red light, tailgate, leave the road or be unacceptably uncomfortable.

For straight-line closing motion, `TTC = gap / closing_speed` when closing_speed>0 is a simple warning metric; it is undefined/infinite for non-closing motion and misses curved crossing interactions. A rough braking-distance model is `d_stop = v*t_reaction + v^2/(2*b)` for assumed deceleration b>0. This depends on friction, delay and relative motion; it is not a universal safety law. Longitudinal jerk is `j=da/dt`; high jerk can harm comfort even below acceleration limits. Trajectory footprint intersection over time, signal violations, time headway, minimum distance and emergency-intervention counts should complement collision rate.

A safety envelope restricts actions/trajectories to an allowed region under explicit modeling assumptions. A runtime monitor can reject actions predicted to violate bounds and trigger braking, but its guarantee is only as good as sensing, modeling, compute latency and feasibility assumptions. Out-of-distribution detection and ensemble disagreement are indicators, not proof that the true hazard is known. A minimum-risk response may be a controlled stop in a suitable location, not simply freezing in a traffic lane.

The [ISO 26262 series](https://www.iso.org/publication/PUB200262.html) concerns functional safety of road-vehicle E/E systems and a safety lifecycle addressing malfunction-related hazards, requirements, verification and configuration discipline. [ISO 21448:2022 (SOTIF)](https://www.iso.org/standard/77490.html/) addresses unreasonable risk from insufficiencies in intended functionality/specification/performance, including relevant perception limitations and foreseeable misuse. These are conceptual summaries of public descriptions, not standards-compliance assessments or substitutes for the full standards.

Simulation success does not establish roadworthiness, a safety case, regulatory approval or compliance with either standard. The present project has no automotive hazard analysis, safety requirements traceability, validated sensor/dynamics models or operational-design-domain evidence. A research prototype can reasonably study constraint monitors, calibrated collision forecasts, emergency policies, uncertainty-triggered replanning, risk-progress tradeoffs and scenario coverage while stating its assumptions.

## 5.5 Six-stage simulation roadmap

**Stage 1 - validate the grid.** Freeze scenes and code versions; fix task grounding, observability, baseline entry-point inconsistency and provenance; reproduce the existing weak policy as a documented negative result. Deliver a shared rollout engine and equal-information baselines. Do not carry ambiguous observations into a new simulator unnoticed.

**Stage 2 - driving-inspired discrete scenes.** Add road/lane/intersection geometry, heading, velocity, traffic lights, explicit other vehicles/pedestrians and lawful maneuvers. Start with scripted traffic, not learned opponents. Separate world state from policy observations; preserve an oracle view for diagnostics. This is a proposed task, not functionality already present.

**Stage 3 - continuous vehicle dynamics.** A simple rear-axle kinematic bicycle has state `(x,y,psi,v)`, control `(a,delta)` and wheelbase L:

\[
\dot x=v\cos\psi,\quad \dot y=v\sin\psi,\quad
\dot\psi=\frac{v}{L}\tan\delta,\quad \dot v=a.
\]

Steering delta changes curvature; heading psi determines travel direction; acceleration a changes speed. Turning radius is `L/tan(delta)` for nonzero steering in this simplified model. Integrate at fixed small dt, bound speed/acceleration/steering and steering rate, include a rectangular footprint and swept collisions. Rear-axle and center-of-mass bicycle variants differ; state the reference point rather than mixing formulas. This low-speed kinematic approximation omits tire slip, lateral dynamics, road friction and high-speed stability. HighwayEnv documents a kinematic bicycle implementation and its assumptions in its [official dynamics guide](https://highway-env.farama.org/dynamics/vehicle/kinematics/).

**Stage 4 - action-conditioned model.** Learn next state/occupancy/reward from collected trajectories; first validate against analytic dynamics and persistence. Use compact states rather than photorealistic video. Include stochastic/hidden actor behavior only after deterministic behavior is understood.

**Stage 5 - closed-loop prediction and planning.** Evaluate short candidate sequences, impose known constraints, execute one action and replan from actual observations. Measure both predictive calibration and resulting behavior; compare model-based planning with an oracle using exactly known dynamics.

**Stage 6 - established simulators.** Choose one platform based on research need, not visual realism alone. Migration is optional; hardware is unnecessary for a well-defined simulation study. Reuse scenario/evaluation schemas, metric logic and controller interfaces. Replace the grid environment, waypoint action mapping, observation visualization and trained checkpoint. Retraining would be a future authorized experiment.

## 5.6 Simulator comparison verified against official sources

Compatibility was checked online on 29 November 2026; no simulator was installed or benchmarked. Resource estimates below are qualitative engineering judgments for small scenarios, not measurements on the user's laptop. Windows installation must be smoke-tested with a pinned release and matching Python wheels.

| Platform | Compute / installation / Windows | Fidelity, traffic, sensors and world-model use | License and recommendation |
| --- | --- | --- | --- |
| HighwayEnv | CPU-oriented small scenarios; pip installation. Official repository says Linux/macOS primary, Windows best effort | Kinematic tactical driving and scripted traffic; state/occupancy or rendered observations; good small transition datasets, limited sensor realism | MIT. Best first driving migration for laptop-scale state-based work. [Install](https://highway-env.farama.org/installation/), [platform policy](https://github.com/Farama-Foundation/HighwayEnv), [license](https://github.com/Farama-Foundation/HighwayEnv/blob/main/LICENSE) |
| CommonRoad | CPU planning/scenario tools; IO pip package; compiled dependencies and individual tools may require extra setup. No blanket Windows guarantee was verified | Scenario descriptions, road networks, dynamic obstacles, vehicle models and goals; not by itself a photorealistic closed-loop sensor simulator. Useful reproducible planning/trajectory experiments | CommonRoad-IO BSD-3-Clause; other tools/datasets have separate terms. Prefer selected IO/vehicle-model tools over installing every package. [Official tools](https://commonroad.in.tum.de/getting-started), [IO README](https://github.com/CommonRoad/commonroad-io/blob/develop/README.md), [license](https://github.com/CommonRoad/commonroad-io/blob/develop/LICENSE.txt) |
| SUMO | CPU traffic simulation; official 64-bit Windows installer and ZIP; moderate network/TraCI setup | Microscopic traffic, signals, car-following/lane changes and pedestrians; good interaction/scenario generation, not a native camera/LiDAR photorealistic engine | EPL-2.0 core; extras/dependencies may have other terms including GPL. Useful once traffic interaction is the research question. [Downloads](https://sumo.dlr.de/docs/Downloads.php), [traffic scope](https://sumo.dlr.de/docs/FAQ.html), [licenses](https://sumo.dlr.de/docs/Libraries_Licenses.html) |
| MetaDrive | Lightweight relative to photorealistic simulators; official repository supports Windows/Linux/macOS. Clone/install plus assets; headless state/top-down modes reduce rendering needs | Procedural roads, traffic, lidar-like state and rendered sensors; good generalization studies. RGB rendering/advanced GPU pipelines add drivers and compute requirements | Apache-2.0 code; verify dataset/assets separately. A later option after state-based experiments work. [Repository](https://github.com/metadriverse/metadrive), [install](https://metadrive-simulator.readthedocs.io/en/latest/install.html), [license](https://github.com/metadriverse/metadrive/blob/main/LICENSE.txt) |
| CARLA | Current 1.0/UE5 guide requires Windows 11 or Ubuntu 22.04/24.04; recommends RTX 3000-series or better, >=16GB VRAM, ~225GB disk. Planning-only `-nullrhi` can omit rendering | Rich vehicle/traffic/sensor simulation; valuable later sensor/world-model evaluation but expensive image datasets/training. Null rendering is not a camera experiment | MIT code; assets/dependencies have separate terms. Defer for a normal laptop. [Current quickstart](https://carla-ue5.readthedocs.io/en/latest/start_quickstart/), [code license](https://github.com/carla-simulator/carla/blob/ue5-dev/LICENSE) |

CARLA's older UE4 quickstart still advertises much lighter requirements and inconsistent package examples; its landing page explicitly redirects users to 1.0. Do not combine old resource numbers with current UE5 installation guidance. Similarly, MetaDrive's advanced CUDA section contains mixed-version examples; use a tested pinned configuration rather than copying every optional command. CommonRoad documentation endpoints partly failed to fetch; the official repository and getting-started page supplied the verified information, while full Windows compatibility remains unresolved.

For a normal laptop, the defensible priority is repaired grid -> compact state-based dynamics/planning -> small HighwayEnv or selected CommonRoad scenarios. A few tens of thousands of state transitions are a reasonable initial pilot scale, subject to timing, storage and coverage checks. A 14B video/action model is a literature reference, not a practical required first experiment. No cloud GPU, physical robot or vehicle is needed for the proposed first study.


# 6. World Models and World Action Models

## 6.1 What a world model is

A world model predicts how a task-relevant environment evolves. A map describes where things are; a policy chooses what to do; a dynamics model predicts what happens next. In learning research, a learned world model is fitted from experience and often uses a compact hidden representation rather than reconstructing every physical detail. A useful prediction must preserve information needed for downstream decisions, not simply produce visually plausible frames.

Suppose the robot faces a narrow passage. A policy can choose 'right' directly. A world model can estimate the consequences of 'right now', 'wait then right', or 'detour', allowing a planner to compare those possibilities. A good model can also generate imagined training trajectories or flag disagreement between predicted and actual outcomes. These are possible uses, not capabilities of the present repository.

The simplest deterministic latent formulation is:

\[
z_t=E_\phi(o_t),\qquad \widehat z_{t+1}=F_\theta(z_t,a_t).
\]

Here o is an observation, E an encoder, z a task-relevant latent state, a an action, and F an action-conditioned transition predictor. Optional heads decode future occupancy, robot position, reward or terminal probability. Repeatedly apply F under `a_t,...,a_{t+H-1}` to obtain an imagined future. A latent that loses active goals or velocity cannot become sufficient merely by calling it a state.

In a POMDP, `z_t=E(o_t)` may be inadequate. Instead infer `z_t` from observation/action history, for example `h_t=GRU(h_{t-1},E(o_t),a_{t-1})`, or maintain a belief distribution. The programmed simulator may know task order and obstacle lifetime, but an observation-only learner cannot recover information never revealed in its history.

## 6.2 Probabilistic action-conditioned prediction

\[
p_\theta(z_{t+1}\mid z_t,a_t),\qquad
p_\theta(z_{t+1:t+H}\mid z_t,a_{t:t+H-1})
=\prod_{k=0}^{H-1}p_\theta(z_{t+k+1}\mid z_{t+k},a_{t+k}).
\]

The product expression assumes the chosen latent is Markov sufficient. Recurrent/belief models condition on their state/history instead. Stochasticity is needed when several futures are valid. Averaging 'pedestrian waits' and 'pedestrian crosses' into one smooth mean trajectory may predict a physically implausible middle outcome. Mixtures, discrete latent variables, ensembles and trajectory sampling offer different ways to represent alternatives.

**Aleatoric uncertainty** reflects irreducible variability relative to the available information, such as random future block births. **Epistemic uncertainty** reflects limited data/model knowledge, such as an unseen layout. An ensemble's spread can approximate some epistemic uncertainty but is not an automatically calibrated probability of failure. Proper scoring rules, reliability checks and shifted-distribution evaluation are needed.

Long-horizon errors compound because a model is evaluated on its own predicted inputs rather than true states. In a stylized Lipschitz setting with one-step error epsilon and amplification L, error can scale like `epsilon * sum_{i=0}^{H-1} L^i`; stochastic dependence, state aliasing and distribution shift complicate this bound. More one-step accuracy alone does not guarantee good long-horizon control. Short receding horizons, multi-step training, real-data aggregation, residual corrections and uncertainty penalties are hypotheses to test.

## 6.3 Action conditioning and counterfactual meaning

A model that predicts future video without actions can learn correlations in common behavior but cannot necessarily answer 'what if the ego brakes instead?' Action conditioning explicitly supplies candidate actions. It allows controlled comparisons only if actions are synchronized with transitions, their meaning is stable and the dataset covers their consequences.

Statistical `p(next|state,action)` from logged driving does not automatically equal an interventional `p(next|state,do(action))`. Expert braking correlates with hazards; unobserved hazards can confound the association. In this simulator, we can clone complete states and random-generator/event state, then intervene with different actions to test action sensitivity under controlled conditions. For real interaction, other agents may respond to ego behavior, so fixed recorded trajectories are an approximation to causal closed-loop response.

A fixed random seed alone is not a complete counterfactual protocol here: action-dependent candidate-cell sets can consume the same draws differently. Serialize initial world state and use indexed exogenous events, or explicitly define response-conditioned dynamics. Do not infer causal validity from a visually plausible rollout.

## 6.4 What 'World Action Model' means

The label is not standardized across all research groups. Two formulations must be separated:

1. **Action-conditioned world model:** `p(future_world | history, candidate_actions)`. A planner supplies actions; the model scores or predicts consequences. This is the appropriate precise name for the proposed first extension in report 07.
2. **Joint world/action model:** `p(future_world, future_actions | history, task)`. The model generates states and actions together, potentially acting as a policy or using generated futures to guide action generation. DreamZero explicitly uses the WAM name for joint video/action modeling. This stronger formulation is not implied by adding a forward MLP to PPO.

A joint distribution can be factorized as `p(actions|history,task) * p(future_world|actions,history,task)` or as `p(future_world|history,task) * p(actions|future_world,history,task)`. Factorizations and training procedures affect action realization and consistency; a beautiful future does not guarantee its co-generated action can cause it. Evaluation must compare actual executed outcomes with predicted ones.

For the BMW interview, clarify which formulation the researchers mean: latent transition prediction for planning, joint action/future generation, or a broader predictive-control model. The supplied role title alone does not establish a proprietary BMW architecture or exact model family. Use precise distributions and evaluation tasks instead of relying on the label.

## 6.5 Policy, simulator, world model, WAM and VLA compared

| Object | Inputs -> outputs | Learned predictive dynamics required? | Repository status |
| --- | --- | --- | --- |
| Programmed simulator | Full state and action -> next state/reward | No, rules are written in Python | Present and verified |
| PPO actor | Observation -> categorical action distribution | No | Present; unsuccessful checkpoint in observed scenes |
| PPO critic | Observation -> expected return | No, value is not next-state prediction | Present |
| Learned encoder | Observation/history -> features/latent | No; objective determines usefulness | Actor/critic MLP features exist, no predictive encoder objective |
| Learned world model | State/history + action -> future-state distribution | Yes | Absent |
| Joint WAM | History/task -> coupled future states and actions | Yes in the cited formulation | Absent |
| VLA | Vision + language/context -> actions | Not necessarily | Absent; regex/optional LLM plus separate grid policy is not VLA |
| A* | Graph, start and goal -> path | No | Present |

The distinction is supported by the training code constructing only `PPO('MlpPolicy',...)`, the loaded policy's actor/critic tensor shapes, and the absence of transition datasets, encoder/dynamics losses or future-state prediction heads. Source: `src/rl/train.py:85-99`, `src/env/manufacturing_env.py:298-366`, `evidence/checkpoint_loaded.json`.

**Explicit answer: the current repository does not contain a learned world model.** It learns `pi(a|o)` and `V(o)`, not `p(s_next|s,a)` or action-conditioned future observations. Although weights may implicitly reflect useful regularities in reward/dynamics, no callable predictive transition model or evidence of accurate forward prediction exists. PPO is model-free; training it inside a hand-coded simulator does not change that classification.

To legitimately become world-model-based, add a documented transition dataset, appropriate observation/history representation, trained action-conditioned dynamics and prediction heads, held-out prediction tests and a planner or learning procedure that actually uses predicted futures. Merely storing transitions or adding an unused encoder is insufficient. Joint WAM claims additionally require a joint action/world modeling objective and validation of realized action-future consistency.

## 6.6 Predictive planning and learned simulation

With a model, a planner can optimize candidate sequences:

\[
a_{t:t+H-1}^*=\arg\max_{a_{t:t+H-1}}
\mathbb{E}_{p_\theta}\left[\sum_{k=0}^{H-1}\gamma^k\widehat r_{t+k}
+\gamma^H V_f(z_{t+H})\right]
-\beta\,\mathrm{Risk}(a_{t:t+H-1}).
\]

Use known geometric constraints separately when possible. Model Predictive Control executes only the first action, observes reality, then solves again. Latent-space planning avoids decoding every pixel, but the latent still needs collision- and task-relevant information. Learned simulation can support policy updates in imagination rather than explicit search, as in Dreamer-style methods; a world model alone does not prescribe which planner to use.

In driving, sensor-level generation is useful for scenario/data synthesis, while state/occupancy-level prediction is often more economical for planning experiments. Neither visual realism nor one-step accuracy alone proves closed-loop benefit. Both open-loop prediction and feedback behavior must be evaluated, with exposure to unseen actions and interaction conditions.

## 6.7 Verified research reading list

This is a selective foundation and contemporary sample, not an exhaustive literature survey or claim that all listed approaches have independently verified performance. Titles/authors/years/links were checked against primary paper records on 29 November 2026. Contributions below summarize the papers' reported methods, not reproduced experiments. Full author rosters for long collaborations are available in the linked official records; lead-author citations are explicitly marked 'et al.' where abbreviated.

### R1. World Models

David Ha and Jürgen Schmidhuber, **2018**, [arXiv:1803.10122](https://arxiv.org/abs/1803.10122). Contribution: compact visual encoding, recurrent probabilistic dynamics and a controller illustrate learning/control through a model. Driving relevance: simulated car-control example, not road deployment. Project relevance: a foundational way to separate representation, transition prediction and control; none of those predictive components is present in this PPO wrapper.

### R2. Mastering Diverse Domains through World Models

Danijar Hafner, Jurgis Pasukonis, Jimmy Ba and Timothy Lillicrap, **2023 preprint**, revised 2024, [arXiv:2301.04104](https://arxiv.org/abs/2301.04104). Contribution: DreamerV3 learns dynamics and improves behavior through imagined trajectories with cross-domain stabilization. Driving relevance: model-based RL mechanism, not a driving-specific validation in this paper. Project relevance: demonstrates why a learned simulator plus policy learning is categorically different from PPO trained only in the real simulator. Do not confuse this exact preprint title with later differently titled publication records.

### R3. Model-Based Imitation Learning for Urban Driving

Anthony Hu, Gianluca Corrado, Nicolas Griffiths, Zak Murez, Corina Gurau, Hudson Yeo, Alex Kendall, Roberto Cipolla and Jamie Shotton, **2022**, NeurIPS, [arXiv:2210.07729](https://arxiv.org/abs/2210.07729). Contribution: MILE jointly learns latent scene dynamics and driving behavior from demonstrations with geometric structure. Driving relevance: simulated urban driving and imagined trajectories. Project relevance: motivates an A*-demonstration dataset and structured state prediction, while its camera/geometry machinery goes well beyond the grid.

### R4. GAIA-2: A Controllable Multi-View Generative World Model for Autonomous Driving

Lloyd Russell, Anthony Hu, Lorenzo Bertoni, George Fedoseev, Jamie Shotton, Elahe Arani and Gianluca Corrado, **2025**, [arXiv:2503.20523](https://arxiv.org/abs/2503.20523). Contribution: controllable multi-view driving generation with action/context conditioning. Driving relevance: future sensor-scene synthesis. Project relevance: clarifies conditioning and scenario generation, rather than providing evidence that a large video generator is needed for small-grid planning. The official [technical report](https://wayve.ai/wp-content/uploads/2025/03/GAIA_2_Technical_Report.pdf) describes its latent modeling setup.

### R5. World Action Models are Zero-shot Policies

Seonghyeon Ye, Yunhao Ge, Kaiyuan Zheng, Shenyuan Gao, Sihyun Yu, George Kurian, Suneel Indupuru, You Liang Tan, Chuning Zhu, Jiannan Xiang, Ayaan Malik, Kyungmin Lee, William Liang, Nadun Ranawaka, Jiasheng Gu, Yinzhen Xu, Guanzhi Wang, Fengyuan Hu, Avnish Narayan, Johan Bjorck, Jing Wang, Gwanghyun Kim, Dantong Niu, Ruijie Zheng, Yuqi Xie, Jimmy Wu, Qi Wang, Ryan Julian, Danfei Xu, Yilun Du, Yevgen Chebotar, Scott Reed, Jan Kautz, Yuke Zhu, Linxi "Jim" Fan and Joel Jang, **2026**, [arXiv:2602.15922](https://arxiv.org/abs/2602.15922). Contribution: DreamZero jointly models future video and robot actions using a pretrained video diffusion backbone. Driving relevance: conceptual predictive-action coupling; experiments concern robotics, not BMW roadworthiness. Project relevance: anchors the joint WAM definition and prevents relabeling a forward MLP as a completed comparable system. Its scale is outside the proposed laptop baseline.

### R6. DriveWorld-VLA: Unified Latent-Space World Modeling with Vision-Language-Action for Autonomous Driving

Feiyang Jia, Lin Liu, Ziying Song, Caiyan Jia, Hangjun Ye, Xiaoshuai Hao and Long Chen, **2026**, [arXiv:2602.06521](https://arxiv.org/abs/2602.06521). Contribution: connects latent future modeling to VLA planning through shared representations. Driving relevance: action-conditioned latent imagination for driving. Project relevance: a modern conceptual comparator for connecting prediction to control without decoding every frame. The repository has neither a VLA nor this shared predictive representation. Preprint claims are not reproduced here.

### R7. Think2Drive: Efficient Reinforcement Learning by Thinking in Latent World Model for Quasi-Realistic Autonomous Driving (in CARLA-v2)

Qifeng Li, Xiaosong Jia, Shaobo Wang and Junchi Yan, **2024**, ECCV, [arXiv:2402.16720](https://arxiv.org/abs/2402.16720). Contribution: learned latent dynamics support RL planning/control in simulated driving. Project relevance: a direct motivating link from model-free baseline to model-based driving experimentation, with a substantially stronger compute/scenario setting. 'CARLA-v2' in the title refers to the paper's benchmark terminology, not a current CARLA software version 2.0.

### R8. RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control

Anthony Brohan et al. (**54 authors**, full roster in the official record), **2023**, [arXiv:2307.15818](https://arxiv.org/abs/2307.15818). Contribution: incorporates robot action tokens into vision-language training. Driving relevance: conceptual multimodal policy conditioning, not an autonomous-driving deployment result. Project relevance: makes the VLA distinction precise; a regex parser alongside a separately trained MLP is not an end-to-end VLA.

### R9. Planning-oriented Autonomous Driving

Yihan Hu, Jiazhi Yang, Li Chen, Keyu Li, Chonghao Sima, Xizhou Zhu, Siqi Chai, Senyao Du, Tianwei Lin, Wenhai Wang, Lewei Lu, Xiaosong Jia, Qiang Liu, Jifeng Dai, Yu Qiao and Hongyang Li, **2023 CVPR**, 2022 preprint, [arXiv:2212.10156](https://arxiv.org/abs/2212.10156). Contribution: UniAD organizes connected driving tasks around planning. Project relevance: informs interface and objective design, while illustrating how far a full driving research pipeline extends beyond the present grid/controller.

### R10. Proximal Policy Optimization Algorithms

John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford and Oleg Klimov, **2017**, [arXiv:1707.06347](https://arxiv.org/abs/1707.06347). Contribution: clipped policy optimization for repeated minibatch updates. Driving/project relevance: controller-training foundation; it is not a learned environment model and provides no driving safety guarantee. Report 03 derives the objective with the repository's values.

### R11. High-Dimensional Continuous Control Using Generalized Advantage Estimation

John Schulman, Philipp Moritz, Sergey Levine, Michael Jordan and Pieter Abbeel, **2015 preprint / 2016 ICLR**, [arXiv:1506.02438](https://arxiv.org/abs/1506.02438). Contribution: exponentially weighted TD-residual advantage estimation. Project relevance: explains configured lambda=.95 and actor-critic variance/bias tradeoffs. The paper's continuous-control tasks do not imply continuous actions in this repository.

## 6.8 Reading strategy for the interview

First derive the policy/transition distinction and describe the observed POMDP. Then read R1/R2 for latent dynamics and imagination, R3/R7 for driving-oriented predictive control, and R5/R6 for contemporary action/world coupling. Use R8 to define VLA precisely. For each paper, ask: what is observed, what is generated, how actions condition futures, how uncertainty is represented, and whether evaluation is open-loop, closed-loop or both. Discuss measured evidence and failure modes rather than quoting unverified leaderboard claims.


# 7. Proposed action-conditioned world-model architecture

**Status: proposed future functionality only. No model, dataset, planner or application change in this chapter has been implemented.** Diagnostic scripts in this audit inspect the existing system; they are not the extension.

## 7.1 Research question and prerequisites

Can an action-conditioned learned world model improve navigation, failure recovery and decisions under dynamic environmental changes compared with model-free PPO and classical planning?

First repair task/observation/controller contracts and establish reproducible scenes. Otherwise a model can appear better simply because it sees a true target that PPO lacks or because its controller avoids a known baseline bug. Keep a frozen original checkpoint as historical evidence; compare new methods against a repaired/retrained PPO baseline only in a future approved experiment.

Start with a **fully observed structured grid**. Expose robot position, active pickup/dropoff target, carrying/task status, remaining step budget, static/dynamic occupancy and, in an oracle variant, timers. Add deliberate partial observability as a separate experiment using a history encoder. Do not silently give a learned planner hidden simulator state that its comparison policy cannot access.

## 7.2 Dataset collection and schema

Record every pre-action and post-action transition, not just terminal summaries:

```text
run_id, episode_id, scenario_id, split_id, generator_version, seed
policy_id, policy_checkpoint_hash, policy_action_probability (if available)
observation_t, action_t, reward_t, observation_t_plus_1
terminated, truncated, collision, task_status_before, task_status_after
active_task_id, steps_remaining, intervention_or_failure_id
optional privileged simulator_state and exogenous_event_id (for diagnostics)
```

Store `terminated` and `truncated` separately; retain terminal observations before auto-reset and never pair an old action with the next episode's initial observation. Time-align action a_t with the transition from o_t to o_{t+1}. Privileged fields are labels/diagnostics unless explicitly permitted in a full-state experiment; do not leak them into an observation-only model at test time.

Collect from random actions for action diversity, A* for successful routes, the existing PPO for stall/collision modes, and mixed policies with occasional interventions to cover near-obstacle/wait/recovery states. Random actions alone waste samples; A* alone excludes failure states and many counterfactual actions. Proposed pilot: collect 20k-50k transitions, inspect coverage, then scale only as needed. A uint8 `(10,10,4)` observation pair needs about 800 bytes per uncompressed transition before metadata; 50k pairs are about 40 MB, versus about 160 MB as float32. These are arithmetic storage estimates, not collected data.

Split by entire episode and scenario/layout family before creating sliding windows, e.g. 70/15/15 train/validation/test groups. The percentages are a proposed starting point, not statistically optimal fixed requirements. Keep all alternate action branches from the same base scene in one split to avoid leakage. Reserve additional layouts/dynamics ranges for OOD testing; use validation only for hyperparameters and freeze test access. Preserve collection-policy and scenario strata to detect coverage imbalance.

## 7.3 Observation encoder: start simply

| Encoder | Strength | Cost/limitation | Proposed role |
| --- | --- | --- | --- |
| Flattened MLP | Small, easy to debug, strong fixed-grid baseline | No translation bias; fixed shape | First baseline for explicit state or 400-cell input |
| Small CNN | Local spatial structure and shared filters | Need goal/status/time context and careful decoding | First grid model: two 3x3 conv layers (16 then 32 channels), small 64-dimensional latent |
| Transformer | Flexible tokens, long-range/entity interactions | Data/compute/regularization overhead on a tiny grid | Defer until interactions/variable entities justify it |

A suggested CNN encodes a channel-first version of the **new documented observation**, then concatenates explicit task/time context and projects to 64 dimensions. For a first transition unit test, even an MLP over `(x,y,goal,occupancy,status,time)` is simpler. Compare against the analytic mover and a persistence predictor before making representation-learning claims. Avoid a large generic visual backbone for binary maps.

## 7.4 Dynamics variants and order of implementation

Begin with an MLP taking `[z_t,one_hot(a_t)]`, with two 128-unit layers and multi-head prediction. This architecture is a testable proposal. Train deterministic motion/task heads first with dynamic spawning disabled. If exact motion cannot be learned, investigate indexing/action alignment and label definitions before adding depth.

Next add probabilistic dynamic-occupancy prediction. A categorical robot-position head, occupancy logits and Bernoulli collision/task/terminal heads support appropriate likelihood losses. A one-step feedforward model is not sufficient for hidden timers/order; either reveal those inputs in the full-state variant or use GRU memory for the POMDP variant. LSTM offers similar recurrent capacity with additional gates; a GRU is a reasonable smaller first temporal model. A Transformer is warranted only if long histories/interactions yield a measured benefit. A probabilistic recurrent latent-state model can combine a deterministic recurrent state with stochastic latent variables, but adds inference/training complexity and should follow clear baselines.

Known robot motion should remain an analytic comparison, not something the study claims is novel. A hybrid residual model can retain known geometry/motion and learn uncertain occupancy evolution. Ensembles (e.g. three independently trained small models initially) can expose disagreement; choose their number after timing/calibration tests, not by claiming a fixed ensemble ensures safety.

## 7.5 Prediction heads and loss

| Prediction | Target/loss | Critical caution |
| --- | --- | --- |
| Next robot position | Categorical over N^2 cells; cross entropy | Exact position accuracy and displacement legality matter |
| Future occupancy | Per-cell Bernoulli/BCE; separate static/dynamic layers | Static-copy dominance can hide failure on rare dynamic cells |
| Dynamic-cell birth/expiry | Probabilities per cell and/or lifetime class | Random births are not deterministically predictable |
| Collision | Bernoulli probability; BCE plus Brier/calibration evaluation | Class imbalance; accuracy alone is misleading |
| Task stage/completion | Status classification and active-task update | Identity/order must be represented explicitly |
| Reward | Scalar regression, or derived exactly from event heads | Known reward rule is a stronger consistency baseline |
| Termination | Successful-completion probability | Do not merge success with timeout; timeout follows known clock |
| Latent consistency | Predict encoder target latent with suitable normalization | Avoid collapsed representations; validate decoded task behavior |

\[
\mathcal{L}=\lambda_x CE(\widehat x_{t+1},x_{t+1})
+\lambda_o BCE(\widehat O_{t+1},O_{t+1})
+\lambda_c BCE(\widehat c_t,c_t)
+\lambda_q CE(\widehat q_{t+1},q_{t+1})
+\lambda_r(\widehat r_t-r_t)^2
+\lambda_d BCE(\widehat d_t,d_t).
\]

Choose and report loss weights on validation data; normalize quantities and inspect per-head metrics so occupancy cannot overwhelm task/collision learning. Known reward can instead be computed from predicted events, eliminating an inconsistent independent reward head. For long horizons, add teacher-forced and free-running multi-step losses with explicit boundary masks. Distinguish rollouts under ground-truth actions from rollouts under planner-chosen actions.

## 7.6 Planning options

Five discrete actions give `5^H` sequences, so exhaustive search becomes expensive rapidly. Start with random shooting over, for example, 128 sequences and horizon 8; these are proposed pilot settings, not measured optimal values. Batch model rollouts on CPU, time them and cap decision latency. Add A*-suggested sequences and wait/detour patterns so random search is not needlessly weak.

Beam search retains top partial sequences, offering structure but risking premature pruning of initially costly good routes. Discrete cross-entropy search updates categorical action distributions toward elite candidates, which may collapse onto a poor mode if uncertainty is ignored. Continuous CEM becomes natural only after introducing steering/acceleration. MPC is the receding-horizon execution scheme that can wrap any of these optimizers. Latent-space planning is the representation used for prediction; it is not an alternative search algorithm by itself.

Score progress, completion and time while constraining known collisions and penalizing predicted risk/uncertainty. One candidate objective is:

\[
J(A)=\frac{1}{K}\sum_{j=1}^{K}\sum_{k=0}^{H-1}\gamma^k\widehat r^{(j)}_{t+k}
-\beta\sum_k\widehat p(C_{t+k}|A)
-\eta\,\mathrm{Disagreement}(A)+\gamma^H V_f(\widehat z_{t+H}).
\]

Collision cost may already be inside predicted reward; an added risk term must be identified as an intentional extra objective, not silently double-counted. Compare all methods under the same external evaluation reward. A chance constraint such as `P(any collision within H)<=alpha` is only as reliable as calibration and dependence modeling; summing marginal probabilities is at best a union bound, not exact joint risk. Use known geometric rejection for currently occupied cells and report unavoidable/newly spawned hazards separately.

## 7.7 Closed-loop pseudocode

```python
# Proposal only: absent from the current application.
obs, info = env.reset(options={"scenario": frozen_scenario})
belief = encoder.initialize(obs)
while not finished:
    candidates = optimizer.propose_actions(history, horizon=H)
    predictions = dynamics.rollout(belief, candidates, ensemble=True)
    feasible = monitor.filter_known_violations(candidates, predictions)
    if not feasible:
        action = fallback.choose_minimum_risk_action(obs, info)
    else:
        action = optimizer.select(feasible, task_cost, uncertainty_cost)[0]
    next_obs, reward, terminated, truncated, next_info = env.step(action)
    logger.record(obs, action, reward, next_obs, terminated, truncated, next_info)
    belief = encoder.update(belief, action, next_obs)
    monitor.compare_prediction_with_observation(predictions, next_obs)
    obs, info = next_obs, next_info
    finished = terminated or truncated
```

```mermaid
flowchart TD
  DATA[Mixed-policy transition dataset] --> FIT[Train encoder and action-conditioned dynamics]
  OBS[Actual observation and history] --> ENC[Encode or update belief]
  ENC --> CAND[Generate candidate sequences]
  FIT --> PRED[Predict futures and uncertainty]
  CAND --> PRED
  PRED --> SCORE[Known constraints plus task and risk scores]
  SCORE --> CHOOSE[Select first action or fallback]
  CHOOSE --> ENV[Execute one action in true environment]
  ENV --> OBS
  ENV --> LOG[Record actual result and prediction error]
```

Existing PPO runs one feedforward prediction per action without explicit future rollout/search. The proposal evaluates alternatives through learned dynamics, then grounds itself in a new actual observation. A model can improve prediction but still worsen control by hallucinating shortcuts; planner outcomes and model exploitation must be tested.

## 7.8 Proposed file structure and contracts

```text
src/scenarios/schema.py                 Scenario, TaskPlan, failure/termination schemas
src/scenarios/generator.py              split-aware layouts and exogenous events
src/controllers/interface.py            act/reset contract, effective controller identity
src/rollout/runner.py                    canonical UI/API/CLI execution and logging
src/world_model/data.py                  grouped trajectory dataset and boundary masks
src/world_model/encoder.py               MLP/CNN and optional recurrent belief
src/world_model/dynamics.py              action-conditioned transition/ensemble
src/world_model/heads.py                 occupancy/position/task/collision prediction
src/world_model/train.py                 supervised dynamics training, manifests
src/planning/shooting.py                 batched candidate generation/scoring
src/planning/mpc.py                      first-action execution/replanning
src/safety/monitor.py                    known constraints, uncertainty and fallback
experiments/compare_controllers.py       frozen scenarios and equal information
experiments/evaluate_predictions.py      open-loop horizons and calibration
tests/test_transition_alignment.py       terminal/reset boundaries
tests/test_planner_contracts.py          controls, constraints and logged outcomes
```

Reuse the existing environment initially after approved fixes, metric conventions where appropriate, A* search and PPO integration. Replace duplicate rollout loops and extend metrics rather than treating the old dashboard as the research engine. Keep datasets/checkpoints/results versioned by hashes and run manifest. A successful first deliverable is a small predictive model with honest held-out behavior, including a negative outcome if analytic planning remains better.


# 8. Research experimental protocol

**Status: proposed study; no new model training or extension implementation occurred.** The numbers in the protocol are planning targets and decision rules, not achieved performance.

## 8.1 Hypotheses and negative results

H1: action-conditioned prediction improves short-horizon robot/event prediction over persistence and action-agnostic prediction on held-out scenes. H2: using those predictions in a fixed-compute planner improves task success/recovery or reduces collisions versus equal-information model-free PPO in dynamic or uncertain scenes. H3: the learned planner may approach but need not surpass a planner using true dynamics. H4: calibrated uncertainty improves selective fallback under distribution shifts, potentially at a progress/latency cost.

The null and scientifically valuable alternatives are explicit: A* may remain superior in deterministic known grids; an analytic mover plus temporal occupancy model may outperform a fully learned transition model; improved one-step accuracy may not improve closed-loop control; uncertainty may be uncalibrated OOD; a larger model may add latency without benefit. Report those outcomes and diagnose coverage/model/planner limitations rather than tuning on the test set until a win appears.

## 8.2 Baselines and what each establishes

| Baseline | Purpose and controls |
| --- | --- |
| Repaired snapshot A* | Cost of classical reactive path planning using common observation/goal information; canonical controller shared across interfaces |
| Time-expanded or lifetime-aware planner | Strong classical baseline when temporary occupancy has predictable timing; prevents claiming learning is necessary for temporal planning |
| PPO, multiple trained seeds | Model-free learned control with same observation/task distribution; frozen historical model remains a separate diagnostic artifact |
| Learned model + fixed planner | Main method; compare same horizon/candidate budget against true and ablated models |
| Analytic motion + learned occupancy | Tests whether learning simple known ego dynamics adds value |
| Persistence / action-agnostic dynamics | Tests whether action-conditioned transition learning beats copying static scenery or exploiting action correlations |
| Optional PPO proposal + world-model scoring | Tests whether learned policy proposals improve search efficiency; report added training/compute |
| Optional true-dynamics oracle + same search | Bounds model error under a fixed optimizer/compute budget; does not imply a globally optimal policy |
| Privileged full-state planner | Quantifies information advantage; label separately from equal-information comparisons |
| Random/wait policy | Sanity check reward scales, event rates and ability to progress |

An oracle that accesses full hidden timers/future events is a different information regime from an oracle that only uses correct stochastic dynamics. Distinguish them. Never give the main method future random seeds/events while denying them to competitors and call the comparison fair.

## 8.3 Scenario controls and split design

Serialize start position, static map, task list/order, step budget, observation rules and dynamics version. Store a difficulty label and reachability facts. Pre-generate candidate exogenous block birth/lifetime events indexed by scenario/time/cell, applying the same documented validity rule to all policies. If ego-dependent exclusion changes realized occupancy, report this policy dependence; matching every realized block is impossible without changing the environment's semantics. For interactive traffic, fix exogenous actor parameters/seeds but let the same response policy react to ego behavior.

Separate environment-generation, policy-initialization, exploration, dataset-shuffle and model-training seeds. Proposed initial study: five independently trained seeds per learned method and 100 common test scenarios, with a smaller pilot for compute estimation. Stratify test difficulty and freeze manifests before selection. Do not infer sample independence from 500 rollout rows when many share the same trained policy or scenario. Repeatability of one seed does not establish robustness.

Train/validation/test split is by complete scenario and episode, not shuffled adjacent transitions. Hold out layout families and task combinations, not merely trajectories from the same map. OOD ranges must be chosen in advance and include at least one type of shift not used for hyperparameter selection. Classify unreachable scenarios separately from reachable ones; either include a known distribution of infeasible tasks with an appropriate failure objective or exclude them by a predeclared generator rule for **all** methods.

## 8.4 Experiment matrix

| Condition | Controlled change | Question / failure trace |
| --- | --- | --- |
| Static grid | Dynamic probability 0; paired reachable scenes | Can every method solve the basic known problem? Is model learning unnecessary here? |
| Temporary blocks | Spawn rate/lifetime ranges, fixed event generation | Does short-horizon prediction improve wait-versus-detour? |
| Unseen layouts | Disjoint topology/layout families | Does a fixed-grid model memorize positions? |
| Higher density | Predeclared obstacle-density bins with reachability checks | How do success and decision time degrade? |
| Stochastic transitions | Controlled slip/action-failure probability | Is uncertainty calibrated and action-conditioned? Proposed change, absent now |
| Partial observation | Local occupancy/history with hidden actor state | Does recurrence help beyond a memoryless method? Goal knowledge must remain equal |
| Unexpected failure | Inject block or actuator fault at a fixed stage/time | Does recovery preserve and complete the same task? |
| Long horizon | Longer routes/task chains, fixed budget accounting | Does compounding error lead to optimism or repeated replanning? |
| OOD dynamics | Held-out lifetime/slip/traffic-response ranges | Can uncertainty/fallback detect and handle shift? |

Do not change density, observation and reward simultaneously in the first experiment. Begin with one controlled factor, then a limited factorial study of meaningful interactions. Keep reward/terminal definitions identical when comparing algorithms on a condition. A modified environment is a new benchmark version, not a continuation of the old CSV experiment.

## 8.5 Open-loop prediction metrics

For teacher-forced one-step tests, feed actual observations/history and the recorded action. For free-running H-step tests, feed model predictions forward under the **same specified action sequence**; report horizons 1, 3, 5, 10 and 20 when episode length permits. Mask after true terminal boundaries and report the effective sample count by horizon. Do not compare different action sequences and attribute all error to dynamics.

| Metric | Definition and reason |
| --- | --- |
| Robot next-position accuracy | Fraction of exact correct next cells; include illegal-move frequency |
| Occupancy IoU | TP/(TP+FP+FN), per dynamic layer and horizon; define empty-union case and aggregate convention |
| Collision prediction | Precision/recall, PR-AUC, Brier score and reliability bins; overall accuracy hides rare collisions |
| Multi-step state error | Grid distance or metric trajectory displacement versus horizon; show tails, not only means |
| Task/event prediction | Status-transition accuracy, pickup/delivery F1 and terminal precision/recall |
| Reward error | MAE/MSE and event consistency; compare against known reward formula |
| Distribution quality | Negative log likelihood/proper scores, coverage of prediction sets and sharpness |
| Uncertainty usefulness | Error-risk versus retained coverage, OOD detection with realistic negatives, calibration before/after shift |
| Action sensitivity | Matched-state counterfactual branches; compare predicted ordering and realized action effects |

Static occupancy dominates the grid. Report moving/new/expired cells separately; a persistence predictor can achieve high overall pixel accuracy without anticipating any change. Calibration is confidence matching empirical frequency, not just low average error or ensemble disagreement. Multi-modal forecasts should reward covering plausible alternatives without rewarding arbitrarily diffuse predictions.

## 8.6 Closed-loop planning metrics

Success is all assigned deliveries within the common budget; report success for every sampled episode, including failures. Collision metrics include events per episode, per action and probability of any collision, with comparable exposure. Grid collision events are attempted blocked moves, not physical crash severity. Task completion fraction counts deliveries; also record pickups, partial-progress stages and timeouts.

For path efficiency, compare successful path length/time with a well-defined oracle: static shortest path under the same fixed task order for static scenes, or a time-aware oracle under matching event knowledge in dynamic scenes. Report success jointly with efficiency; conditioning only on successes can favor a controller that fails hard cases. Count waits separately from moves and report deadline completion. Recovery success must preserve original scenario/task identity, use a fixed post-failure budget and include total attempts/steps/latency. Resetting to a new scene is not a recovery success.

Measure decision latency median/p95/p99, total wall time, model parameter count, dataset collection interactions, training time and peak memory on identified hardware. Warm up, control Torch thread count/device and batch size, include candidate generation/rollout/scoring, and separate UI animation time. A reported mean without tail latency is insufficient for a control loop. No such latency benchmark was executed in this audit.

## 8.7 Statistical analysis

Use paired per-scenario differences, not differences between unrelated scene means. Report Wilson intervals for simple binomial success proportions as descriptive summaries; with clustered seeds/scenarios, use a hierarchical or cluster bootstrap rather than treating every rollout as independent. Bootstrap learned-policy seeds and scenario groups, report 95% intervals and disclose small-cluster limitations. For paired binary outcomes consider McNemar's test under its assumptions; paired permutation tests can evaluate scalar differences. Multiple metrics/conditions require predeclared primary outcomes and multiplicity handling for confirmatory claims.

Show raw per-seed values, effect sizes and intervals even if a p-value is not significant. Statistical significance is not practical relevance or automotive safety assurance. Five policy seeds is a practical pilot recommendation, not a power calculation; revise study size after measuring variance and the smallest meaningful effect without using the final test set.

## 8.8 Ablations and model exploitation

Remove action conditioning, temporal memory, uncertainty penalty and model-predictive replanning one at a time. Compare full-state versus observation-only access, analytic versus learned ego motion, one-step versus multi-step loss, random versus A*/mixed data, dataset size and planner horizon/candidate budget. Hold optimizer and compute fixed when isolating dynamics model quality; separately chart performance versus compute for complete systems.

Inspect planner-selected imagined trajectories with unusually high value and their realized counterparts. A planner can actively seek model errors. Track prediction discrepancy under executed actions, novelty of visited states, constraint interventions and repeated oscillation/stall cycles. Evaluate a fallback using the same external metric and count its cost; a method that succeeds by silently delegating every decision to A* has not established learned-planner benefit.

## 8.9 Acceptance criteria and stopping rules

Engineering gate: valid schemas, no terminal/reset mixing, deterministic replay under declared conditions, baseline edge cases passing, and exact effective-controller provenance. Prediction gate: action-conditioned model beats persistence/action-agnostic baselines on relevant dynamic/event metrics across validation seeds and does not rely on privileged leakage. Planning gate: a predeclared primary success/risk metric has a practically meaningful paired improvement with an interval excluding no benefit, while meeting a declared laptop latency budget (pilot target p95 <=100ms, to be measured).

A useful pilot effect threshold might be five percentage points in success or a meaningful collision reduction at matched success/latency; these are proposed targets, not universal research standards. If differences are smaller, uncertain or negative, report them. Do not claim safety from zero observed collisions: even under independent trials, the approximate 'rule of three' upper 95% event-rate bound is 3/n, and real scenario dependence can make that estimate inappropriate. Never use an underpowered toy study as a road-risk estimate.

Publish a run manifest with code commit, configuration hash, data/split hashes, model hash, interpreter/dependency versions, hardware and seed roles. Save full trajectories and failure categories. Freeze the protocol before the final test; document deviations explicitly. A careful negative result identifying when learned prediction does not improve known-grid planning can be more scientifically credible than a fragile headline improvement.


# 9. BMW PhD interview preparation

## 9.1 Thirty-second explanation

"I built a simulated factory navigation project combining a custom Gymnasium environment, a PPO policy, an A* baseline and modular planning/execution wrappers, with API and dashboard interfaces. The evaluation exposed an important limitation: the saved PPO policy fails to complete tasks and A* performs better. The language plan is also not yet connected to the environment's sampled tasks. I would present it as a foundation in sequential decision-making and failure analysis. My next research step would be an action-conditioned dynamics model evaluated in closed-loop planning before moving to driving simulation."

Approximately 90 words; rehearse for natural timing. Do not call the proposed predictive model completed work.

## 9.2 Two-minute explanation

"The motivating problem is a robot collecting objects and delivering them through a factory while avoiding obstacles and responding to temporary blocked zones. I represented it as a grid with five movement actions and automatic pickup and delivery. I integrated Stable-Baselines3 PPO for learned navigation and A* as a classical baseline, then added Planner, Executor, Evaluator and Recovery wrappers and demonstration interfaces.

The important technical lesson is that integration does not by itself establish intelligent behavior. My parser produces structured task descriptions, but the executor currently resets the environment to independently sampled tasks, so language does not yet ground the robot's mission. The software agents are sequential modules, not multi-agent reinforcement learning. Recovery retries a newly reset scene rather than diagnosing and repairing the same failed task.

The PPO model is a feedforward actor-critic MLP over four grid channels. Those channels hide the active pickup and obstacle lifetimes, so the policy faces partial observability. Existing results show zero PPO successes in twenty episodes against nineteen for A*. A separate seeded diagnostic also found policy stalling and repeated collisions. The comparison needs stronger controls because A* has privileged task information and the original evaluation is unpaired.

This connects to autonomous driving through closed-loop decision-making, prediction uncertainty and rigorous evaluation, rather than vehicle realism. The current code has no learned world model. I propose learning action-conditioned future state and occupancy, comparing it with analytic dynamics, then testing whether predictive planning improves recovery under controlled uncertainty. A negative result against A* would still be useful if it explains the model's limitations clearly."

Approximately 260 words; adjust speaking pace instead of omitting limitations.

## 9.3 Five-minute technical explanation

"The project investigates a simplified manufacturing task: move a robot to an active pickup, then to its delivery location, while avoiding static obstacles and temporary blocks. I chose a grid so I could inspect state transitions and compare a learned policy with an interpretable planner. The current configured problem is ten by ten, fifteen static obstacles, three prioritized tasks and a two-hundred-step limit. Actions are four cardinal moves plus staying. Pickup and delivery are automatic on arrival, so this is navigation and task-stage simulation rather than manipulation.

The environment returns a ten-by-ten-by-four float tensor. It marks obstacles, all pending pickups, the current delivery target while carrying and the robot. A full simulator state also contains ordered task records, their priorities and statuses, the active task index, temporary-block timers and step count. That difference matters: two states can have the same observation but different active tasks or block lifetimes and therefore different outcomes for the same action. I can demonstrate this with constructed equal-observation pairs. I would describe the policy-facing problem as partially observable, although the complete simulator state can define an MDP.

The PPO integration uses Stable-Baselines3 MlpPolicy. The checkpoint flattens four hundred features into separate actor and critic branches, each with two sixty-four-unit tanh layers. The actor outputs five categorical logits and the critic a scalar value. Four DummyVecEnv environments collect rollouts in one process. The configured learning rate is three times ten to the minus four, gamma .99 and GAE lambda .95. Saved defaults include 2,048 steps per environment, minibatches of 64, ten epochs and clip range .2. The fifty-thousand-step request produced 57,344 saved steps because PPO completes full rollouts.

PPO optimizes a clipped probability-ratio objective weighted by estimated advantage. The critic and GAE reduce variance, while clipping discourages some excessive policy updates; it does not impose a formal trust-region or safety guarantee. This model learns an action distribution and expected return, not the next-state transition distribution. The simulator's Python update rules are programmed dynamics, not a learned world model.

Reward is exactly minus .1 per step, minus five per collision attempt, plus one for pickup and plus ten for delivery. It penalizes time but does not explicitly reward shortest distance, task priority or recovery. With sparse discovery and hidden goals, a collision-averse policy can stall. That is a plausible explanation, but I would test observation, exploration and reward factors separately rather than claim one proven cause.

The baseline uses Manhattan-heuristic A* on a snapshot of occupancy, navigating to the environment's privileged active target. It is appropriate for the known deterministic geometry. I found two different baseline execution loops: offline evaluation handles empty paths and clears blocked routes, while incremental execution has an already-at-target crash and stale-cache behavior. These inconsistencies must be repaired before claiming an algorithm comparison.

The orchestration layer parses a command, executes, aggregates metrics and optionally retries. The task list is currently ignored by execution, and retry resets the world. The Streamlit dashboard has a separate loop with different dynamics/horizon defaults and no recovery. I would not describe it as a fully language-grounded or adaptive multi-agent system.

Evidence is mixed in an instructive way. Six smoke tests pass, but focused diagnostics reproduce important defects. Original artifacts show PPO zero-of-twenty success and A* nineteen-of-twenty. A new twenty-scene paired-initial-state diagnostic also found zero PPO successes, while A* completed all scenes. The saved checkpoint uses newer dependencies than requirements, causing loading to fail in the pinned environment. These findings make reproducibility and failure analysis the strongest current engineering contribution.

For a World Action Model PhD, I see this as a foundation, not direct prior completion of the role's research. My next study would collect mixed-policy transitions, use a compact encoder and action-conditioned probabilistic transition model, and compare a receding-horizon planner against repaired A*, PPO and an oracle with true dynamics. I would evaluate prediction horizons, calibration, closed-loop success, collisions, recovery and decision latency on held-out scenarios. I would distinguish that forward model from a joint world/action generator and from a VLA policy. Once the protocol is reliable, I would move to a laptop-scale driving environment with heading, velocity, lane rules and kinematic bicycle dynamics, preserving uncertainty and safety limitations explicitly."

Approximately 700 words; intended for a five-minute explanation with pauses. Use a diagram and invite follow-ups if the interviewer wants depth on one component.

## 9.4 Role alignment matrix

Assessment is based on the supplied role title, not an independently inspected BMW job advertisement or internal architecture. Interview relevance is a reasoned inference.

| Area | Existing repository evidence | Gap / improvement | Likely relevance |
| --- | --- | --- | --- |
| RL knowledge | SB3 PPO integration, reward/action/observation definitions | Derive PPO/GAE and explain failure; library use alone does not prove mastery | High foundation |
| Sequential decisions | Multi-stage pickup/delivery, horizon | Explicit task/history representation and causal action effects | High |
| State-action modeling | Programmed discrete transitions | Learned, probabilistic, history-aware dynamics absent | Central gap |
| Simulation engineering | Custom Gymnasium environment | Validation, realistic dynamics, sensor/traffic models absent | High |
| Experimental design | Baseline and CSV metrics | Paired scenarios, multiple training seeds, holdouts and uncertainty | Central improvement |
| Policy evaluation | Deterministic checkpoint inference | Trajectories, OOD and latency, fair information access | High |
| Classical planning | A* search and task-stage control | Dynamic time-aware planning, continuous feasibility | High |
| Dynamic environments | Random block birth/expiry | No moving/interactive agents, velocities or intent | Useful concept, limited fidelity |
| Failure analysis | Reproducible software/policy defects identified in audit | Same-scene failure diagnosis and recovery experiment | High research skill if understood |
| Predictive modeling | No learned transition model | Dataset, model, losses, open-/closed-loop tests | Central gap |
| World-model knowledge | No original implementation evidence | Explain latent dynamics, joint WAM distinction and model exploitation | Central conceptual preparation |
| Automotive domain | No driving source or results | Bicycle dynamics, maps, interaction, sensor uncertainty | High new learning |
| Safety-critical systems | Collision penalty only | Constraints, monitoring, ODD, safety lifecycle and evidence limits | High |

Overall: a **useful foundational project with indirect relevance**, insufficient on its own as evidence of prior World Action Model or autonomous-driving research. It can support a credible interview if you understand its implementation and limits deeply, own the negative results and propose a disciplined extension. It should not be marketed as production robotics, a learned simulator or validated driving technology.

## 9.5 Credible contribution language

Say: "I integrated PPO and A* in a custom navigation simulator and investigated why the learned baseline failed." Say: "The software separates planning, execution and evaluation, but task grounding and failure-aware recovery remain incomplete." Say: "I propose an action-conditioned model and a controlled comparison; it is not yet implemented."

Avoid claiming an RL performance improvement, adaptive task replanning, multi-agent RL, end-to-end language control, world-model development or automotive safety assurance. If asked about AI coding assistance, report your actual process honestly. Git history cannot establish which files were generated or manually authored. Explain concrete checks you personally understand; this audit's newly generated reports/diagnostics were produced with coding-agent assistance, but that does not establish historical authorship of the application.

## 9.6 Preparation exercises

Trace one pickup/delivery by hand and compute reward. Construct two indistinguishable observations with different active tasks. Derive one PPO clipped update for positive and negative advantage. Explain why a time-limit bootstrap differs from success termination. Draw the actual API and dashboard paths without connecting nonexistent calls. Design a fair same-scene A*/PPO comparison, then explain why matching seeds alone is insufficient for exogenous events. Finally, define a small falsifiable world-model hypothesis and describe what a negative result would teach.


# 10. Technical interview questions and model answers

Seventy-five questions, grouped into fifteen themes. **Repository** states what the inspected implementation demonstrates. **Concept** states the technical explanation or a proposed improvement; it does not claim you already implemented it. Use these answers as study material, not as a substitute for being able to derive and demonstrate the mechanisms. Code anchors and executed evidence are detailed in reports 01-04; verified research references are in report 06.

## 10.1 Project architecture

### Q01. What problem does your project actually solve?

**Repository:** It simulates one point robot completing fixed-order pickup/dropoff tasks on a randomized grid. A* usually succeeds in the inspected samples, while the saved PPO controller does not. **Concept:** The abstraction studies navigation and sequential task stages, not manipulation, perception or physical manufacturing. Its engineering value is exposing a complete simulator/controller/evaluation loop that can be inspected. I would describe successful classical navigation and an unsuccessful learned baseline separately, rather than imply the full hybrid system solves arbitrary manufacturing instructions.

### Q02. Does the user's instruction determine the robot's destination?

**Repository:** No. The regex parser returns string-valued task dictionaries, but `ExecutorAgent.run` ignores them and resets randomly sampled coordinate tasks. Two distinct commands produced identical seeded episodes. **Concept:** A grounded system needs a station registry, validated task IDs/coordinates, a plan-to-environment interface and tests that changing a destination changes execution. Parsing text correctly is only one layer; grounding and verifying the resulting goal are separate contracts.

### Q03. Does Streamlit call the backend orchestration pipeline?

**Repository:** No. It calls its own `run_live_episode`, creates a new environment, predicts actions and accumulates metrics directly. It uses .03 dynamic probability and a UI horizon, unlike configuration .02/200. **Concept:** A shared rollout runner would make API, CLI and UI behavior comparable. Rendering can subscribe to recorded step events while controller choice, task binding, recovery and termination remain centralized. Shared imports alone do not establish shared execution semantics.

### Q04. Which modules are independently reusable?

**Repository:** A* accepts explicit grid/search inputs and metric aggregation accepts episode dictionaries; these are the least coupled utilities. RuleBasedAgent reads private environment state; the checkpoint requires `(10,10,4)` observations. **Concept:** Reuse should follow contracts, not class names. Define typed observations, actions, scenarios and results; keep controllers separate from simulator internals. A driving migration can retain evaluation structure but must redesign geometry, controls, state representation and policy parameters.

### Q05. What is the main architectural defect?

**Repository:** The plan-to-task boundary is missing, and several rollout implementations disagree on controller edge cases and recovery. A returned plan can look executable without affecting behavior. **Concept:** I would first make task/scenario injection explicit and test end-to-end semantics, then consolidate one rollout engine. Adding more agents or an LLM would not fix a broken contract. The priority is observable correctness, traceable controller identity and same-task failure handling.

## 10.2 Python and software engineering

### Q06. Why are mutable globals risky in FastAPI?

**Repository:** One global environment/executor is shared; requests temporarily change `use_rl`, and restoration lacks `try/finally`. Concurrent synchronous requests can interleave. **Concept:** Request-scoped state or isolated simulation jobs avoid cross-request task/controller corruption. A lock can serialize a prototype but limits throughput. Use `try/finally` for restoration and return effective per-run metadata. This is a source-level risk; the audit did not perform concurrent load testing or observe an actual race.

### Q07. Are optional dependencies really optional here?

**Repository:** Optional import guards exist, but importing the baseline through `src.rl` eagerly imports train/evaluate and therefore SB3. The API can also swallow checkpoint-load errors. **Concept:** A dependency is optional only if the complete import/execution path works without it. Lazy imports, narrow exception handling and explicit availability status make that true. A fallback should reveal why it occurred, rather than silently changing the algorithm under the same apparent request.

### Q08. What makes a model artifact reproducible?

**Repository:** A ZIP and pinned requirements exist, but their versions disagree; the old stack cannot deserialize the checkpoint. No original seed manifest is saved. **Concept:** Persist code commit, interpreter and transitive package versions, config/data/split hashes, seed roles, hardware, training logs and checkpoint hash. Reproducibility includes loading and inference, not just having weights. Exact GPU determinism may remain limited, so report numerical tolerance and statistical reproducibility separately.

### Q09. How would you improve error handling?

**Repository:** Model loading can silently return None; planner network exceptions escape its JSON fallback; invalid generation parameters can hang; zero retries cause an unbound variable. **Concept:** Validate at boundaries, catch expected exceptions narrowly and preserve typed failure reasons. Return no-path, incompatible-model and exhausted-budget statuses explicitly. Unexpected programming errors should be logged and surfaced. Error handling must preserve evidence and avoid silently reporting a different controller as successful requested behavior.

### Q10. What tests matter more than adding many smoke tests?

**Repository:** Six tests assert mostly types and keys; they miss task grounding, empty paths, controller labels and numerical metrics. **Concept:** Write tests around meaningful contracts: known state/action reward, identical scenario replay, plan-induced task changes, unreachable/already-at-goal distinction, all vector slots, restoration after exceptions and source-independent BFS comparison. Use small deterministic fixtures that fail on real defects. A test that merely re-creates a dictionary in the implementation adds little confidence.

## 10.3 Gymnasium and simulation

### Q11. What is the Gymnasium reset/step API?

**Repository:** Raw reset returns `(obs,info)` and step returns `(obs,reward,terminated,truncated,info)`; current consumers unpack these correctly. **Concept:** Terminated means the task's terminal condition, truncated means an external cutoff such as a time limit. SB3 VecEnv has a different interface and auto-reset behavior. Treating a raw reset tuple as an observation or bootstrapping from the next episode's initial state creates errors. Preserve terminal observations and boundary flags when collecting transition data.

### Q12. Is your environment an MDP or a POMDP?

**Repository:** Complete simulator state can define an MDP, but policy observations hide active pickup identity, order, timers and time budget. Equal-observation counterexamples produce different rewards/transitions. **Concept:** It is a POMDP from the policy's view. Recurrence can summarize available history but cannot reconstruct arbitrary never-observed priority perfectly. First establish a full-observation benchmark with an explicit active goal; then introduce intentional partial observability as a controlled research factor.

### Q13. Is the environment deterministic when seeded?

**Repository:** Seeding controls a private Python RNG; initial scenes and identical action histories can be replayed. Random dynamic births still define stochastic transitions in the task formulation. **Concept:** A seeded implementation is a reproducible sample of a stochastic process, not a fully predictable policy input. With diverging actions, robot-dependent birth candidate sets can produce different events from matching RNG draws. Exact counterfactual replay needs saved state and explicit exogenous event semantics.

### Q14. What does a dynamic obstacle mean in your simulator?

**Repository:** It is a blocked coordinate with an integer lifetime, sampled by one global per-step Bernoulli trial. It does not move or choose actions. **Concept:** A traffic participant needs velocity, heading, shape, intention and response to ego behavior. Temporary occupancy is a useful minimal uncertainty experiment but a weak interaction model. Calling these blocks moving vehicles would exaggerate fidelity and obscure the prediction variables a driving world model actually needs.

### Q15. Why does state accounting matter?

**Repository:** Environment tracks steps/task index; runners track rewards/collisions/deliveries. Caller caps and recovery attempts are not unified into one termination/cost record. **Concept:** Metrics depend on a consistent episode definition. Separate pickup and delivery events, true terminal versus timeout, caller cancellation, exception and retry budget. Preserve task/scenario identity across recovery. Otherwise an easier reset scene or omitted failed attempts can inflate success and make reward/path comparisons misleading.

## 10.4 Reinforcement learning fundamentals

### Q16. What exactly does the PPO model learn?

**Repository:** A categorical policy `pi(a|o)` and scalar expected-return critic `V(o)` through actor/critic MLPs. **Concept:** The actor chooses behavior; the critic supplies a baseline and bootstrapped learning targets. These weights can implicitly reflect environment regularities without providing an explicit next-state predictor. Learning high return is different from learning a calibrated physical model. No transition loss or next-observation head exists in this repository.

### Q17. Why PPO instead of DQN?

**Repository:** PPO is selected directly in training; no DQN comparison or recorded algorithm-selection study exists. **Concept:** PPO is convenient for stable actor-critic experimentation and discrete actions, whereas DQN is a plausible replay-based value-learning alternative with potentially better sample reuse. Neither fixes ambiguous observations or sparse discovery automatically. I can justify PPO as an integration choice, but cannot claim it was empirically optimal. A fair comparison would share representation, scenarios and tuning budget.

### Q18. What is exploration versus exploitation here?

**Repository:** PPO samples categorical actions during learning and uses deterministic prediction in evaluation. Its saved entropy coefficient is zero. **Concept:** Exploration gathers information or reaches new states; exploitation selects behavior currently estimated to yield high return. Zero entropy bonus does not eliminate sampling, but can permit early collapse toward waiting. Curriculum, demonstrations or intrinsic signals are proposed remedies to test, with separate controls so improved performance is not wrongly attributed to PPO alone.

### Q19. How do on-policy and off-policy learning differ?

**Repository:** PPO collects recent rollouts, optimizes them for ten epochs and then collects new data; it has no persistent replay dataset for arbitrary old behavior. **Concept:** On-policy objectives rely on the collecting policy or controlled corrections around it. Off-policy algorithms are designed to reuse other behavior distributions, such as DQN/SAC replay. PPO's importance ratio supports its local surrogate, not unrestricted reuse of stale expert/random datasets. A dynamics model can instead be trained supervised on mixed-policy transitions.

### Q20. What does discounting change?

**Repository:** Gamma is .99 in training, not part of environment reward computation. **Concept:** Discounting weights earlier rewards more strongly and limits distant return contribution; `1/(1-gamma)` is a rough effective scale, not a strict planning horizon. It can favor quick pickup over distant delivery under uncertainty. The exact episodic undiscounted metrics remain separate. Compare algorithms with the same external objectives and disclose gamma rather than treating reward and discounted value as interchangeable.

## 10.5 PPO mathematics

### Q21. Explain the PPO probability ratio and clipping.

**Repository:** Epsilon=.2 and the stored behavior-policy rollout provides old action log probabilities. **Concept:** The ratio `pi_new(a|o)/pi_old(a|o)` measures how an update changes the probability of a sampled action. The clipped surrogate takes a pessimistic minimum with advantage-weighted clipping. Positive advantage stops gaining beyond ratio 1.2; negative advantage stops gaining from ratios below .8. It discourages selected excessive updates, but does not impose a strict KL bound or guarantee improvement/safety.

### Q22. Why have an actor and a critic?

**Repository:** Separate two-layer 64-unit branches output action logits and a scalar value. **Concept:** The actor defines the policy; the critic estimates expected return to reduce variance and support bootstrapping. A state-value baseline does not need to predict the physical next state. Critic error can bias bootstrapped advantages and destabilize updates. Inspect value loss/explained variance alongside task success rather than assuming actor-critic architecture implies successful learning.

### Q23. Derive the role of GAE.

**Repository:** Gamma=.99 and lambda=.95. **Concept:** Form TD residual `delta=r+gamma*V(next)-V(current)` with correct boundary handling, then sum residuals with powers of `gamma*lambda`. This blends shorter bootstrapped estimates with longer return estimates. Smaller lambda typically reduces variance while increasing dependence on critic accuracy; larger lambda uses longer noisy outcomes. Advantages are learning estimates, not exact causal action values. SB3 also normalizes them within its update procedure.

### Q24. Why can saved steps exceed requested timesteps?

**Repository:** Four environments times 2,048 rollout steps gives 8,192 transitions per collection. Seven full collections give 57,344, exceeding the requested 50,000. **Concept:** Many on-policy implementations finish the collection/update unit rather than stopping halfway through the target. Distinguish environment transitions, vector steps, episodes, epochs and optimizer minibatches. Mislabeling these counters makes sample-efficiency claims unreliable. This explanation is confirmed by metadata, without rerunning training.

### Q25. How are time limits handled in value learning?

**Repository:** Success sets terminated; reaching the horizon without success sets truncated. Inspected SB3 code bootstraps timeouts using the terminal observation. **Concept:** A true terminal often has no continuation value, while a time limit can cut off an otherwise continuing process. Bootstrapping must match the objective and state representation, particularly if the finite deadline itself defines the task. Never bootstrap using an auto-reset next-episode observation. Explicit remaining time helps represent a genuine finite-horizon task consistently.

## 10.6 Reward engineering

### Q26. State the exact reward function.

**Repository:** `-.1 -5*collision +1*pickup +10*delivery`, with task interactions restricted to the active task. Priority and recovery have no separate reward. **Concept:** For T steps, C collision attempts, P pickups and D deliveries, total is `-.1*T-5*C+P+10*D`. This identity validates logs and reveals which outcomes are missing. A full successful three-task collision-free run has return `33-.1*T`. Do not describe an unimplemented distance or recovery bonus.

### Q27. Does it reward the shortest path?

**Repository:** There is a time penalty and discounting, but no distance shaping or optimal-path target. **Concept:** Among equal successful outcomes without collisions, fewer steps improve return, so there is indirect efficiency pressure. Under uncertainty or differing completion/collision outcomes, maximizing return need not minimize geometric distance. Compare path efficiency using an appropriate reference and report waits, failures and safety tradeoffs. A* directly minimizes snapshot path length; PPO optimizes expected discounted reward.

### Q28. Why might the policy learn to wait?

**Repository:** Waiting for 200 steps costs -20; collision attempts cost an additional -5 each. Native inference chose stay 89.7% of the time, with some repeated-collision episodes. **Concept:** Sparse success, hidden active targets, limited data and zero entropy bonus can make cautious stagnation locally attractive during optimization. This is a set of plausible mechanisms, not a proven causal diagnosis. Vary one factor at a time and inspect visitation, action entropy and success-event frequency.

### Q29. Is a collision penalty a safety constraint?

**Repository:** No action filter or formal constraint exists; collisions leave position unchanged and continue the episode. **Concept:** A penalty trades risk against other return terms and can permit harmful behavior when compensated. A hard constraint or safety monitor explicitly limits allowed actions under stated assumptions, though imperfect models/sensing can still fail. In driving, risk severity, exposure, rules and fallback capability require separate evidence. No scalar reward alone establishes safety compliance.

### Q30. How would you improve the reward scientifically?

**Repository:** Current event reward is simple and inspectable; no redesign was performed. **Concept:** First repair observability and evaluation so reward changes are interpretable. Test potential-based shaping `gamma*Phi(next)-Phi(current)` with carefully matched assumptions if dense progress is needed; arbitrary distance bonuses can alter optimal behavior or create loops. Keep an unchanged external success/safety metric, audit event totals, and compare against reward-free classical planning. More reward terms are not automatically a better task definition.

## 10.7 A* and classical planning

### Q31. Explain A*'s heuristic and optimality conditions.

**Repository:** Unit-cost cardinal moves with Manhattan heuristic, merged static/dynamic blocked cells and a heap. **Concept:** Manhattan distance is admissible and consistent on this static graph, supporting shortest-path search under standard bookkeeping/nonnegative-cost conditions. Dynamic changes invalidate a frozen path's future feasibility; they do not make the static heuristic wrong. A* correctness must be distinguished from execution correctness. The audit found zero distance mismatches against BFS on 100 small static scenes.

### Q32. Why use RL if A* already solves this problem?

**Repository:** Current results establish no learned-policy advantage; A* is the stronger observed controller. **Concept:** RL needs a justified target such as unknown stochastic dynamics, partial observation, interactive traffic or long-horizon competing objectives. Even then, compare against temporal planning, belief-aware control or other strong classical methods. Learning is not necessary merely because a simulator is dynamic. A rigorous project can conclude that known-grid search is sufficient and study where that conclusion breaks.

### Q33. What happens for an empty or unreachable path?

**Repository:** A* returns `[]` when start equals goal and `None` when no route exists. `run_episode` handles both with stay; `compute_action` handles only None and crashes on `pop(0)` for empty. **Concept:** These are different contracts: already-at-target should trigger interaction/completion processing, while unreachable needs wait/replan/failure status. Testing only the offline episode loop misses an API/dashboard execution defect. Consolidate controller behavior instead of maintaining duplicated fixes.

### Q34. How should dynamic replanning work?

**Repository:** Offline baseline clears paths after collisions or a known next-cell block; incremental Executor behavior can retain stale waypoints. **Concept:** Revalidate paths against current observations, replan from actual position after rejected moves and include time if known block expiry matters. A newly appearing block between action selection and movement remains uncertain. Replanning is reactive; anticipating occupancy requires a temporal model. Neither mechanism can guarantee collision freedom without explicit assumptions about update order and observability.

### Q35. How do A* and PPO computational costs differ?

**Repository:** A* searches at most a small 100-cell graph; PPO uses a 60,038-parameter network after costly training. No latency benchmark exists. **Concept:** PPO amortizes decision computation into training, while A* searches online. On tiny maps, search can already be inexpensive, so network inference is not an automatic advantage. Report end-to-end latency distributions, sample collection and training compute. Compare equal information and task difficulty rather than generic claims that learning is faster or more general.

## 10.8 Agent orchestration

### Q36. Are the four software agents independent learning agents?

**Repository:** No. They are modules with fixed invocation/branching, mostly deterministic rules and no shared learning objective or independent policies. PPO is the single learned controller. **Concept:** Software-agent naming, classical autonomy, hierarchical control, LLM tool use and multi-agent RL are different categories. MARL would involve multiple interacting learning policies and an appropriate joint environment/reward formulation. The present orchestration can be useful modular design without claiming that stronger category.

### Q37. Is the planner LLM-powered?

**Repository:** Optional LangChain code exists, but default configuration disables it; API passes no key/model settings and dashboard explicitly disables it. The audit did not call an LLM. **Concept:** A fixed LLM-to-JSON parser is still not autonomous tool selection or a language-conditioned motor policy. Validate schema, station grounding and failure handling if enabled. Deterministic parsing may be sufficient for a small station vocabulary and offers lower cost and easier reproducibility.

### Q38. Does recovery genuinely adapt after failure?

**Repository:** It receives only the original command, invokes the same planner and resets/retries execution; no failure trace is used. **Concept:** Adaptive recovery should preserve the failed mission, diagnose blockage/collision/timeout and select an appropriate response, such as route repair, waiting or a different controller. Measure recovery on the same problem with all attempt costs. A successful new random scene is evidence of retry, not causal evidence that a failure was resolved.

### Q39. What does EvaluatorAgent observe?

**Repository:** Only completed episode dictionaries, reduced through `compute_metrics`; it does not observe live trajectories or interrupt unsafe actions. **Concept:** A post-hoc evaluator summarizes behavior, whereas a runtime safety monitor influences behavior. Both are useful but serve different roles. For driving, preserve detailed events and exposure-normalized metrics and add an independently specified intervention layer. Calling a statistics wrapper a safety evaluator would overstate implemented capability.

### Q40. How would you make the system more agentic without an LLM?

**Repository:** Current decisions are fixed controller selection and success-based retry. **Concept:** Add explicit goals, stateful execution context, failure diagnosis, a small controller-selection policy and auditable decision records. Rule-based transitions among navigate, wait, replan and abort can be autonomous and testable. Use an LLM only for a real language-understanding need, with a validated boundary. More autonomy should mean observable goal-directed adaptation, not additional class names or unnecessary probabilistic parsing.

## 10.9 Experimental methodology

### Q41. Were the original PPO/A* results fairly paired?

**Repository:** No. Evaluation runs PPO then A* on successive unseeded resets. A* also has privileged active-task access absent from PPO observations. **Concept:** Share serialized initial scenes, observation/goal information, budgets and metrics; use common exogenous-event rules. Keep a privileged oracle as a separately labeled baseline. Identical environment class and average episode count do not guarantee identical difficulty or information. A comparison can be informative without supporting a causal algorithm-superiority claim.

### Q42. Are identical seeds sufficient for fairness?

**Repository:** Constructor seeds reproduced all 20 initial scenes in the new diagnostic, but dynamic spawn candidates depend on robot/task state. **Concept:** Matching seeds controls initial random draws, not necessarily policy-dependent event streams. Use indexed exogenous event schedules or cloned RNG/state with documented semantics, and permit identical interactive agents to react to different ego actions. Compare initial-state pairing and realized-dynamics comparability separately. A seed is a reproducibility tool, not a complete experimental design.

### Q43. How should confidence intervals be computed?

**Repository:** Existing outputs contain means only and one trained policy. **Concept:** Use paired scenario differences and multiple trained seeds; account for both seed and scenario clustering. A hierarchical bootstrap or appropriate mixed analysis avoids pretending repeated rollouts from one policy are independent training runs. Wilson intervals summarize a simple binomial rate under assumptions, but do not measure all generalization uncertainty. Report raw values, effect sizes and intervals, with significance tests secondary to practical relevance.

### Q44. What does zero observed collision mean?

**Repository:** Original PPO rows have no collisions but also no deliveries; new scenes reveal repeated collisions. **Concept:** Zero events in a finite sample is not zero risk, and a policy that never moves can appear safe while being useless. Report progress jointly with risk and exposure. Under independent trials the rough rule-of-three upper event probability is 3/n at 95%, but scenario dependence and distribution shift limit that interpretation. Toy event rates do not estimate road safety.

### Q45. How do you separate training and test scenarios?

**Repository:** No explicit split exists; resets resample one generator without recorded seeds. **Concept:** Group trajectories by complete layout/scenario before splitting, keep adjacent windows and counterfactual branches together, and reserve unseen topology/dynamics ranges. Tune on validation, freeze test manifests and record dataset hashes. A new random seed can still sample familiar layouts and does not by itself establish OOD generalization. Report exact shift dimensions and whether they were used for method selection.

## 10.10 World Models

### Q46. What is the difference between a policy and a world model?

**Repository:** PPO maps an observation to action probabilities; no transition predictor exists. **Concept:** A policy answers 'what should I do?', while an action-conditioned world model answers 'what may happen if I do this?'. A critic predicts return, not necessarily the next world state. A planner can use a world model to derive actions, or a policy can learn within imagined rollouts. These components can coexist but require distinct objectives and validation.

### Q47. Does PPO understand environmental dynamics?

**Repository:** Its weights may encode correlations useful for reward, but no next-state output or predictive accuracy test exists, and observed control is unsuccessful. **Concept:** Avoid anthropomorphic claims. A model-free policy can exploit learned regularities without reconstructing causal dynamics. Conversely, a good forward predictor may not choose useful actions. Define 'understand' operationally through counterfactual prediction, calibration and control tests, rather than infer it from a neural network or simulator interaction.

### Q48. How would you predict future observations conditioned on actions?

**Repository:** This is proposed, not implemented. **Concept:** Collect aligned `(o,a,r,o_next,flags)` transitions; encode the observation/history, combine the latent with action embedding, predict next latent/state and decode task-relevant outputs. Use probabilistic heads for stochastic occupancy and history for hidden state. Validate action sensitivity with alternate actions from matched states. Compare against persistence, action-agnostic prediction and analytic motion so the model cannot succeed merely by copying static cells.

### Q49. How would you evaluate multi-step accuracy and avoid compounding errors?

**Repository:** There are no predictive rollouts. **Concept:** Roll the model forward under fixed recorded or intervention action sequences, compare with true futures at increasing horizons and mask episode boundaries. Separate teacher-forced from free-running results and report relevant events, not only pixels. Short MPC horizons, multi-step losses and additional real data can help but need ablations. Replanning limits accumulated execution error; it does not prove the imagined future is correct or remove systematic optimism.

### Q50. Why not learn everything in pixels?

**Repository:** Observations are symbolic binary grids, not camera images. **Concept:** State/occupancy models are cheaper, interpretable and better matched to the first decision-making question. Photorealistic prediction can spend capacity on textures unrelated to control, while a compact latent can still miss safety details. Choose representation by task and evaluate its sufficiency. Camera world models become appropriate when studying perception-conditioned prediction, but require much more data, geometry and compute than this initial laptop experiment.

## 10.11 World Action Models and VLA

### Q51. What does World Action Model mean?

**Repository:** No WAM is implemented. **Concept:** Terminology varies: a forward model predicts futures conditioned on supplied actions; a joint WAM, such as the cited DreamZero formulation, generates coupled future states/video and actions. Define the conditional distribution explicitly. A forward MLP plus an optimizer is legitimately model-based planning, but not automatically the same architecture as a joint video/action foundation model. Clarify the intended meaning in the interview before comparing methods.

### Q52. How is a WAM different from a VLA?

**Repository:** Neither exists; the parser and PPO are separate and not grounded together. **Concept:** A VLA typically predicts actions from visual/language context; a joint WAM includes future-world prediction as part of modeling/generation. Hybrids can share latents and objectives, so the distinction concerns trained inputs, outputs and losses rather than a mutually exclusive label. Neither a natural-language interface nor a grid tensor alone establishes a VLA. Refer to RT-2 and DreamZero with their actual evaluation domains.

### Q53. What is action-future consistency?

**Repository:** No generated action/future pairs are available. **Concept:** A jointly generated future must be realizable by the accompanying actions in the actual environment. Plausible video alone is insufficient. Execute generated controls from matched initial conditions and compare predicted and realized states/events, accounting for stochasticity. Test multiple candidate actions and policy-induced distribution shift. This links generative modeling to closed-loop evaluation and is a more meaningful control criterion than appearance fidelity alone.

### Q54. What literature would you connect to this project?

**Repository:** There is no paper implementation or citation-supported new algorithm. **Concept:** World Models/Dreamer clarify latent dynamics and imagination; MILE/Think2Drive connect prediction to simulated driving; GAIA-2 illustrates controlled future generation; DreamZero anchors joint WAM terminology; DriveWorld-VLA links latent prediction and multimodal planning. Report 06 gives verified titles/authors/years/links. Explain mechanisms and limitations rather than imply their reported gains transfer to a tiny grid or were reproduced here.

### Q55. What is a defensible laptop-scale WAM-related contribution?

**Repository:** It would be an extension. **Concept:** Study when action-conditioned compact dynamics improve recovery under controlled uncertainty, with equal-information PPO, strong temporal classical planning and true-dynamics references. Add an action/world consistency experiment if later learning actions jointly. Novelty should be a clear hypothesis, method or evaluation insight, not just applying a large model name. A small reproducible study with calibrated uncertainty and honest negative results can be more informative than an infeasible foundation-model training plan.

## 10.12 Autonomous driving

### Q56. Where do perception, prediction and planning differ?

**Repository:** The grid supplies exact symbolic occupancy and goals; no sensor perception exists. **Concept:** Perception estimates current scene entities; prediction forecasts possible future actor/world evolution; planning chooses ego behavior/trajectory under objectives and constraints. Their uncertainty and interfaces interact. A model can integrate them, but evaluation still needs to distinguish errors. Calling the environment's occupancy array perception would hide sensing, localization, tracking and calibration problems central to real driving.

### Q57. How would you extend to continuous vehicle dynamics?

**Repository:** Current robot makes instantaneous unit moves and has no heading/speed. **Concept:** Introduce `(x,y,heading,speed)` and acceleration/steering actions in a kinematic bicycle model with wheelbase, fixed dt, footprint and bounds. Turning radius depends on steering; control sequences create trajectories rather than grid jumps. Validate integration and collision geometry, then add actuator delay/steering-rate limits. The low-speed model omits tire slip and high-speed stability, so explicitly restrict its operating assumptions.

### Q58. Which simulator would you start with?

**Repository:** No driving simulator is integrated. **Concept:** Start with the repaired grid or a small state-based HighwayEnv task; its Windows support is best effort and must be smoke-tested. CommonRoad supports reproducible motion-planning scenarios, SUMO traffic interaction and MetaDrive procedural driving. Current CARLA is substantially heavier and should follow a justified sensor-fidelity need. This recommendation is based on official documentation, not a measured benchmark or guaranteed installation on this laptop.

### Q59. How do modular and end-to-end driving architectures compare?

**Repository:** It uses modular software wrappers but is not a full driving stack. **Concept:** Modular pipelines have explicit interfaces and localized debugging; learned end-to-end systems optimize larger sensor-to-trajectory/action mappings and can retain auxiliary heads/maps/safety control. End-to-end does not imply the absence of structured representations. Both require closed-loop robustness and safety evidence. Public research architectures illustrate possibilities; this audit does not establish BMW's proprietary production design.

### Q60. How would you handle unseen traffic situations?

**Repository:** Random blocks do not represent traffic interaction or OOD detection. **Concept:** Define an operational domain, evaluate held-out actor behaviors/layouts/weather as appropriate, model multiple futures and detect uncertainty or representation novelty. Use conservative runtime constraints and a tested minimum-risk response when confidence is insufficient. Avoid claiming uncertainty solves unknown unknowns. Report failure and intervention rates, domain coverage and latency; unseen interactive situations may invalidate both learned predictions and classical assumptions.

## 10.13 Safety and uncertainty

### Q61. How would you represent uncertainty?

**Repository:** Current policy outputs action probabilities, but these are not calibrated collision probabilities or a dynamics uncertainty model. **Concept:** Use probabilistic transition/event heads for outcome variability and ensembles or Bayesian approximations for some model uncertainty. Test likelihood, Brier score, reliability and selective prediction under shift. Separate uncertainty about the world from stochastic policy choice. A narrow ensemble can agree confidently on a shared error, so disagreement is evidence to evaluate, not a safety certificate.

### Q62. How would you evaluate safety in closed-loop simulation?

**Repository:** Only collision attempts and completion are logged. **Concept:** Use scenarios with right-of-way, following, crossing and occlusion; measure collisions/near misses, rule violations, minimum distance, TTC where appropriate, acceleration/jerk, intervention and minimum-risk behavior. Normalize by exposure and report progress alongside conservatism. Use independent monitors and targeted stress tests, with explicit simulator/actor limitations. Successful scenarios cannot establish real-road safety or standards compliance.

### Q63. Explain ISO 26262 and SOTIF conceptually.

**Repository:** No safety lifecycle or compliance artifacts exist. **Concept:** ISO 26262 addresses functional safety and malfunction-related hazards of vehicle E/E systems through a development lifecycle. ISO 21448 addresses unreasonable risks from intended-functionality insufficiencies, including relevant sensing/performance limits and foreseeable misuse. These are complementary concerns, not interchangeable collision metrics. A research prototype can borrow hazard/assumption/validation discipline, but citing standards or passing simulation tests does not demonstrate compliance.

### Q64. Can a chance constraint guarantee no collision?

**Repository:** No probabilistic safety constraints exist. **Concept:** A constraint such as predicted collision probability below alpha depends on calibration, model completeness and correct aggregation across time/actors. It bounds a modeled risk, not necessarily true-world risk. Distribution shift, hidden hazards and actuator limits can invalidate assumptions. Known geometric constraints, runtime monitoring, conservative fallback and explicit residual-risk reporting complement probability estimates. Zero predicted risk is especially suspect outside data coverage.

### Q65. What is the difference between comfort and safety?

**Repository:** Neither physical comfort nor vehicle stability is modeled. **Concept:** A non-colliding trajectory can still have harsh braking, excessive jerk or steering changes; comfortable smooth motion can still violate right-of-way or follow too closely. Evaluate acceleration, jerk, steering/rate limits and legal/safety constraints separately. In emergencies some comfort cost is acceptable to reduce hazard. A single weighted reward can obscure these tradeoffs, so expose component metrics and priority rules.

## 10.14 Research design

### Q66. What would constitute a meaningful PhD contribution?

**Repository:** Current integration is educational engineering, with no established predictive-model novelty. **Concept:** A contribution could be a new action/world consistency method, uncertainty-aware planning approach, controlled evaluation protocol or well-supported finding about failure/generalization. It needs a precise gap, falsifiable hypotheses, strong baselines and evidence beyond one simulator/seed. Merely adding a Transformer, calling wrappers agents or improving a dashboard is insufficient research novelty. Scope the claim to what the experiments can actually establish.

### Q67. How do you distinguish action correlation from causal effects?

**Repository:** The simulator allows controlled actions, but original evaluations do not record counterfactual branches. **Concept:** Clone full state and exogenous conditions, intervene with alternate actions and compare outcomes. Logged expert actions can be confounded by hidden hazards, so a conditional predictor is not automatically causal. Include diverse action coverage and identify unobserved variables; for interactive traffic, allow other agents' responses under the same rules. Explain where the simulator supports interventions and where realism assumptions remain.

### Q68. What if the learned model performs worse than A*?

**Repository:** PPO already performs worse in inspected samples; a learned model has not been tested. **Concept:** Report the result and separate prediction error, planner error, information access and computational budget. Compare with true dynamics under the same search to isolate model bias. Check whether deterministic known navigation leaves little benefit for learning. A negative result can motivate a more meaningful uncertainty/interaction question, but do not manipulate reward/difficulty or omit strong baselines to manufacture an advantage.

### Q69. Which ablations would you prioritize?

**Repository:** None exist. **Concept:** First explicit goal versus old observation, then analytic versus learned ego dynamics, action-conditioned versus action-agnostic prediction, memory versus one frame and uncertainty-aware versus expected-return planning. Hold dataset, seed bank, planner budget and external metrics fixed. Measure model/planner quality separately. Later vary horizon and data collection mixture. Prioritize ablations that distinguish plausible mechanisms rather than many cosmetic network variants with no research question.

### Q70. How would you make recovery a scientific experiment?

**Repository:** Recovery currently resets the scene, so its success is not same-task repair. **Concept:** Inject a controlled disturbance into a fixed reachable task, preserve scene/mission identity and compare recovery policies under identical post-failure budgets. Record detection latency, decision time, interventions, success, collisions and total cost. Include wait/replan/classical fallbacks and an oracle. A method that abandons hard tasks or silently resamples cannot claim an improved recovery rate.

## 10.15 Critical analysis and personal ownership

### Q71. What is your most important negative result?

**Repository:** Saved PPO completes none of 20 episodes, and a new seeded diagnostic also gives zero success with predominant staying and some repeated collisions. **Concept:** This shows that integrating a mature algorithm is not evidence of a solved task. I would explain the hidden-goal problem, exploration/reward hypotheses and evaluation limitations, then propose tests that isolate causes. I should not generalize from one failed checkpoint to all PPO or assert a single cause without intervention.

### Q72. What parts were generated using coding agents?

**Repository:** Four coarse commits do not establish historical authorship or generation provenance. This audit's reports/diagnostic scripts were generated with coding-agent assistance. **Concept:** Answer from your actual development records, identifying generated scaffolding, reviewed changes and independently understood decisions. Do not invent a personal authorship narrative. Responsible ownership means being able to trace behavior, reproduce defects, justify changes and explain validation limits regardless of the original authoring tool.

### Q73. How did you validate and correct AI-generated code?

**Repository:** Existing tests pass but missed important defects; this audit reproduced those defects without editing application code. No corrections were implemented here. **Concept:** Describe only validation you actually performed: reading execution paths, testing meaningful contracts, comparing A* with an independent reference and checking artifact/runtime compatibility. Future corrections need targeted regression checks and integration validation. Do not claim that a coding agent's confident explanation, a passing smoke suite or this proposed fix list proves corrected behavior.

### Q74. What are the limitations of grid-based simulation?

**Repository:** Point geometry, five moves, exact binary occupancy and memoryless temporary blocks omit physical vehicle/traffic behavior. **Concept:** Missing continuous dynamics, sensing errors, finite footprints, latency, actor interaction and legal/comfort constraints restrict transfer. A grid remains useful for isolating task observability, model error and planning tradeoffs cheaply. Its value is controlled abstraction, provided conclusions stay within it. Demonstrating success here would still not prove a driving system works.

### Q75. What would you do first with one week or one month?

**Repository:** Defects and evidence are now documented; no application changes or retraining were authorized. **Concept:** In one week, understand/reproduce key traces, correct your spoken claims and prepare an evidence-based presentation. After change approval, fix task grounding, observation and controller/evaluation contracts. In a month, add a small transition dataset/model and fixed-budget MPC comparison with strong baselines. Prioritize scientific validity and uncertainty analysis before a new UI, large language model or photorealistic simulator.


# 11. Research and development roadmap

All development below is **proposed**. This audit authorizes documentation and reports-only diagnostics; it did not authorize source fixes, retraining or overwriting experiments. Time estimates assume focused part-time work on a normal laptop and familiarity with Python/PyTorch. They are planning estimates, not guaranteed delivery dates.

## 11.1 Plan A: one-week interview preparation

Goal: accurately explain and defend the existing project, reproduce its limits and present a precise research direction. Estimated effort: **20-28 hours**; no model training required.

| Day / effort | Task and dependencies | Deliverable and validation | Risk / research value |
| --- | --- | --- | --- |
| 1 / 3h | Read reports 01-02 with all 22 source files; draw actual flows | Annotated source map; explain ignored plans and UI/backend separation without notes | Mistaking intended architecture for actual behavior; builds ownership |
| 2 / 4h | Trace controlled reset/collision/pickup/delivery; inspect POMDP counterexamples | Hand-computed reward trace and observation table checked against diagnostics | Hidden task order easily overlooked; strengthens formulation |
| 3 / 4h | Derive PPO ratio/GAE, inspect saved network and hyperparameters | Explain actor/critic, 57,344-step count, sampling versus deterministic prediction | Memorizing terminology without derivation; establishes RL fluency |
| 4 / 3h | Read saved CSV/NPY and validation logs | Reproduce aggregate arithmetic; distinguish original versus new diagnostic | Overclaiming fairness/convergence; builds experimental honesty |
| 5 / 4h | Read selected world-model papers and design one small experiment | One-page research question, model schema, primary metric and strong baselines | Conflating joint WAM/VLA/forward prediction; clarifies research gap |
| 6 / 3-5h | Practice 30s/2m/5m explanations and challenging questions | Timed recorded practice, identify unsupported claims and weak derivations | Unknown original coding-agent provenance; answer honestly |
| 7 / 2-5h | Mock technical interview, focus on failures and study limitations | Ten-minute technical walkthrough plus defensible next-step protocol | Too much presentation polish; prioritize depth |

Claims can be corrected immediately in interview notes and CV wording you control; modifying repository README/source is a separate approved task. Acceptance: explain the true pipeline, derive the reward/PPO examples, discuss six passing tests versus reproduced defects, distinguish model-free policy from world model, and propose an experiment that can fail honestly. If time is scarce, prioritize these before learning every advanced paper detail.

## 11.2 Plan B: four-week technical extension

Goal: a reproducible grid-world action-conditioned prediction and planning study. Estimated effort: **70-100 hours**. Prerequisites: approval for application changes, frozen baseline artifacts and a deliberately selected dependency environment.

| Week / effort | Tasks and dependency order | Expected deliverables | Validation / principal risk |
| --- | --- | --- | --- |
| 1 / 18-24h | Explicit Scenario/TaskPlan; active goal/time observation; consolidate controller loops; fix empty path/cache/retries/labels; versioned evaluator | Correctness patch, shared rollout runner, typed termination/controller metadata, baseline manifest | Regression cases cover reproduced defects; same input yields same intended task. Risk: schema change invalidates old policy; label it historical |
| 2 / 16-24h | Freeze grouped splits, collect mixed random/A*/PPO trajectories, inspect action/event coverage; implement persistence/analytic motion baselines | Dataset schema and manifest, coverage plots, one-step baseline report | No reset-boundary or split leakage; exact analytic transition checks. Risk: dataset lacks success or rare hazards |
| 3 / 20-28h | Train small MLP/CNN transition model; add probabilistic occupancy/events; compare one-step and free-running horizons | Versioned predictive model, per-head accuracy/calibration, failure examples | Beat relevant trivial predictors on held-out validation; no predictive claim if static copying dominates. Risk: POMDP aliasing/model collapse |
| 4 / 16-24h | Fixed-budget random shooting/MPC; paired A*/PPO/model/oracle evaluation; limited essential ablations | Reproducible closed-loop comparison, latency distribution, negative-result discussion | Same information/reward/budget; trajectories retained; test set frozen. Risk: model exploitation or insufficient compute for multiple seeds |

If five training seeds cannot fit the budget, reduce model/scenario complexity and call results a pilot; do not silently replace seed replication with many episodes from one policy. Reserve a held-out final test. Research value: isolate whether predicting uncertain occupancy helps wait-versus-detour and same-scene recovery, rather than trying to beat A* on known deterministic motion.

## 11.3 Plan C: three-month research prototype

Goal: a small driving-inspired predictive planning system with uncertainty and closed-loop evaluation. Estimated effort: **180-260 hours** over twelve weeks, conditional on Plan B correctness. No physical robot/vehicle or expensive cloud GPUs is required for this state-based scope.

| Period / effort | Tasks | Dependencies / deliverables | Validation / risks / value |
| --- | --- | --- | --- |
| Weeks 1-2 / 30-40h | Finish scenario/evaluator contracts and strong grid baselines; approve/pin driving platform pilot | Plan B core; reproducible benchmark harness | A*/analytic/reference checks; risk inherited defects; foundation for trustworthy comparisons |
| Weeks 3-4 / 30-40h | Roads, lanes, intersections, signal/priority rules, scripted actors; choose compact observation/history | Documented operating domain and scenario bank | Rule checks and actor-state traces; risk scope creep; isolates interaction difficulty |
| Weeks 5-6 / 35-50h | Bicycle dynamics, footprint collisions, control/steering-rate limits; analytic controller/MPC baseline | Unit/trajectory reference checks, continuous-control interface | Time-step sensitivity and braking/turn tests; risk treating kinematics as full vehicle physics |
| Weeks 7-8 / 30-45h | Collect trajectories; train probabilistic/recurrent dynamics or residual occupancy predictor | Grouped data splits, uncertainty/calibration report | Multi-horizon and action-sensitivity tests; risk hidden-state ambiguity and poor coverage |
| Weeks 9-10 / 30-45h | Predictive planner and runtime monitor; disturbance/recovery scenarios; uncertainty/fallback ablations | Closed-loop controller, intervention logs and latency profile | Same-domain classical/model-free/oracle comparison; risk overconservative stalling/model exploitation |
| Weeks 11-12 / 25-40h | Held-out/OOD study, multiple seeds, failure taxonomy and manuscript-style report | Frozen test results, reproducibility package and limitations | Paired effects/intervals, no selective exclusion; risk underpowered comparisons; strongest research deliverable |

Continuous PPO would require a new policy/action-space design and separate training, not reuse of the old five-action checkpoint. A compact state model plus sampling-based planner can precede any learned continuous policy. For Windows, test a selected HighwayEnv release or small CommonRoad toolchain in an isolated environment; defer CARLA unless sensor fidelity becomes a necessary research question and resources are available.

## 11.4 Stop, simplify and advance criteria

Do not advance to driving visuals if tasks, splits or controller identity are still ambiguous. If a small model cannot predict deterministic motion, debug data/action alignment before increasing architecture size. If prediction is accurate but planning is poor, compare the same planner with true dynamics. If A* or analytic MPC wins, report the conditions and isolate uncertainty/interaction factors rather than weakening the baseline. If latency misses the declared budget, shorten horizon, reduce candidates, use structured proposals or simplify representation and measure the tradeoff.

The desired output is scientific depth: precise questions, controlled evidence and known failure boundaries. Dashboard enhancements, multi-agent branding and large-model integration should be optional consequences of a validated research need.


# 12. Limitations, quality assessment and priorities

## 12.1 Transparent scoring rubric

These are judgment scores of the **inspected repository before any proposed fixes**, not of the author's potential or these audit documents. Common anchors: **0** absent; **1-2** skeletal/unreliable; **3-4** functional pieces with major gaps; **5-6** coherent prototype with meaningful validation; **7-8** rigorous, reproducible and robust within scope; **9-10** exceptional mature evidence with strong external validation. Each category applies its own criterion below; scores are not a statistical measurement and are not averaged into a misleading overall grade.

| Dimension | Score / 10 | Criterion, evidence and reason |
| --- | --- | --- |
| Code quality | 4 | Readability/types/docstrings are useful, but duplicated loops, stale comments, unvalidated inputs and reproduced edge crashes limit correctness |
| Modularity | 5 | Distinct env/controller/utilities exist; direct private-state access and eager imports undermine substitutability |
| Architecture | 3 | End-to-end intent is clear, but plan grounding is absent, recovery resets and dashboard diverges |
| Test coverage quality | 2 | Six observed passing smoke tests; no semantic PPO/API/UI/failure coverage and vacuous parser assertion; no line percentage measured |
| Reproducibility | 2 | Package pins and old artifacts exist, but artifact versions disagree, seeds/splits/manifests are absent and outputs are ignored |
| Experimental rigor | 2 | Baseline and metrics are present; unpaired scenarios, privileged information and no repeated training seeds/intervals/ablations |
| Documentation accuracy | 2 | Extensive source docstrings and remote README intent, but no local README and important documented integration/capability mismatches |
| Error handling | 2 | Some import/config guards, but silent algorithm fallback, empty-path/zero-retry errors and no exception-safe flag restoration |
| Configuration management | 3 | Central YAML covers basics; UI hardcodes different values and several keys are ignored/not forwarded |
| Model management | 2 | Final serialized model exists; no provenance manifest, compatible lock, periodic/best snapshots or artifact registry |
| Deployment readiness | 1 | Demonstration API/UI only; shared mutable state, absent request limits/isolation and weak readiness checks |
| Research novelty | 1 | Existing methods assembled without an evidenced new algorithm/hypothesis study or validated learning advance |
| Robotics relevance | 3 | Goal navigation, collision events and task stages; no perception, dynamics, manipulation or middleware/hardware |
| Autonomous driving relevance | 2 | Transferable decision/evaluation concepts, but no driving geometry, actors, rules, controls or results |
| World-model relevance | 0 | No learned transition model, predictive training data/objective or predictive planner; future proposal is not existing evidence |

Portfolio quality: a useful demonstration scaffold if claims are corrected and critical behavior is explained. Research-prototype quality: currently insufficient for strong comparative learning claims, but small enough to repair and use for a controlled study. Production readiness: low; neither service robustness nor physical-system safety is established. Calling this production-grade or a completed World Action Model project would not be defensible.

## 12.2 Critical defects and first actions

| Priority | Issue and source | Impact | Proposed action / verification |
| --- | --- | --- | --- |
| Critical C1 | Ignored tasks, `executor_agent.py:105-136` | User intent disconnected from executed mission | Ground station/task IDs and inject validated scenarios; instruction-changing test |
| Critical C2 | Hidden active task/timers, `manufacturing_env.py:225-246` | Ambiguous policy problem and unequal baseline information | Explicit observation contract or intentional POMDP with memory; equal-observation tests |
| Critical C3 | `rule_based.py:79` empty pop | Backend/UI incremental control can crash at valid already-reached goal | Define empty/no-path semantics and consolidate controller; overlap task regression |
| Critical C4 | Checkpoint/requirements mismatch | PPO load fails under declared stack; API silently uses baseline | Artifact-native environment manifest and fail-visible compatibility check |
| High H1 | Unpaired evaluation and privileged A* | Unsupported causal performance claims | Frozen scenario bank, equal information, multi-seed controlled protocol |
| High H2 | Stale incremental path | Blocked path repeatedly consumed without feedback | Revalidate/clear after rejected motion; shared canonical runner |
| High H3 | Callback logs env zero only | Misleading training-curve coverage | Per-slot returns or Monitor; synthetic multi-slot termination test |
| High H4 | Retry new scene / zero budget error | Recovery claims inflated; valid config can crash | Preserve failed mission, return all attempts and validate budget |
| High H5 | API label/restoration/shared state | Controller identity may be wrong; concurrency/error risks | Store effective controller before execution; request-scoped state and finally restoration |
| High H6 | Weak policy without convergence evidence | Learned navigation claim unsupported | Diagnose observations, visitation/exploration/reward before future retraining |

These are proposed code actions requiring explicit approval under this task. No source correction was made during the audit. The immediate non-code recommendation is to revise interview claims and use the negative results accurately.

## 12.3 Medium-priority improvements

Validate grid capacity, task counts, probability/horizon ranges and request bounds; cap rejection sampling and classify unreachable missions. Consolidate config paths and pass actual LLM settings only when intentionally enabled. Add consistent success/truncation/exception reasons and original task IDs. Preserve rollout trajectories and pickup counts. Use structured model-load status in health/readiness and return effective controller in every result. Remove tracked bytecode through an approved change and define interpreter/packaging/CI conventions.

Replace mixed-unit comparison charts with separate metrics and uncertainty, log per-seed results, snapshot model/config/data versions and save outputs to unique runs. Add same-task recovery metrics including all cost. Address planner JSON schema/type validation and network error handling if that optional path is ever used. None of these requires a new LLM framework.

## 12.4 Optional enhancements

After correctness and a meaningful research question, consider recurrent policy baselines, imitation initialization, learned occupancy residuals, constrained sampling-based planning, procedural driving scenes and uncertainty-aware fallback. A richer UI/replay can help inspect failure cases after canonical trajectory logging exists. ROS, photorealistic video, multi-robot RL, LangGraph or large VLA/WAM integration should follow an explicit need and resource budget; they are not prerequisites for credible foundational research.

## 12.5 What the audit cannot establish

No historical training run was reproduced and no new model was trained. Saved metadata proves settings/runtime and a loadable artifact, not learning success or original command provenance. Six tests passed under the pinned base Python 3.10 stack; artifact inference ran under matching Python 3.13. A native HTTP TestClient check was blocked by missing `httpx`; direct Python handlers do not validate HTTP transport, concurrency or deployment. Streamlit's actual loop was instrumented headlessly, not visually operated in a browser. Optional LLM behavior was inspected but never called. No full automotive standard text, job advertisement or BMW internal design was inspected.

The read-only inference diagnostic uses one saved model and twenty scenes. Matching initial scenes improves control, but policy-dependent random events and lack of held-out guarantees remain. Passing BFS comparisons covers small static searches only. Reproduced POMDP counterexamples establish insufficiency, but do not measure how much each hidden variable caused training failure. No real-world robotics/driving, regulatory safety or broad generalization conclusion is supported.

## 12.6 Most valuable next development step

Create the scenario/task/observation/rollout contract and repair existing controller/reporting defects in one scoped approved change. Verify it with the concrete cases already failing in `reports/diagnostics/`. Freeze a reproducible classical baseline and label the old PPO as historical. Only then collect transition data and run the simplest meaningful predictive-model experiment. This sequence improves scientific interpretability before increasing algorithm or simulator complexity.


# 13. Evidence and validation log

## 13.1 Audit identity and evidence hierarchy

Audit date: 29 November 2026, Europe/Berlin. Local HEAD `ab62bdaacfe5fe227d92769b406758b987884f82`; Git status was clean at the first inspection. Once the authorized report directory was created, `?? reports/` was expected. There are 61 tracked files, including bytecode, plus seven ignored model/result artifacts protected by hashes. All 22 Python source files (2,368 physical lines), configuration, requirements, ignore rules, three tests, two experiment wrappers, local artifacts and four available commits were inspected. IDE/cache files were inventoried; package implementations were inspected selectively for relevant SB3 defaults/API behavior.

Evidence precedence is unchanged source and executed diagnostics, then artifact contents/metadata, then public documentation, then explicit interpretation/proposal. All source line references point to the local unchanged snapshot. Online README contents were read separately because no README exists in the local tree. Remote sources were not fetched into Git and no assumptions of identical remote source were made.

## 13.2 Exact substantive commands and outputs

All commands were run from `C:\Users\admin\Desktop\agentic-rl-manufacturing` unless the script itself specifies otherwise. The following subprocess commands were logged by the diagnostic runner; output files are under `reports/evidence/`.

| Command | Exit | Captured output |
| --- | --- | --- |
| `git status --short` | 0 | `initial_git_status.txt` |
| `git log --all "--format=%H %aI %s" --stat` | 0 | `git_history.txt` |
| `git ls-files` | 0 | `tracked_inventory.txt` |
| `git check-ignore models/ppo_manufacturing.zip results/comparison.csv` | 0 | `ignored_artifacts.txt` |
| `C:\Users\admin\AppData\Local\Programs\Python\Python310\python.exe -B -m pytest src/tests -q -p no:cacheprovider --junitxml=reports/evidence/pytest.xml` | 0 | `pytest.txt` |

The parent PowerShell diagnostic invocations were:

```powershell
& 'C:\Users\admin\AppData\Local\Programs\Python\Python310\python.exe' -B reports/diagnostics/audit_repository.py 1> reports/diagnostic_stdout.txt 2> reports/diagnostic_stderr.txt
& 'C:\Users\admin\AppData\Local\Programs\Python\Python313\python.exe' -B reports/diagnostics/audit_repository.py --native 1> reports/diagnostic_native_stdout.txt 2> reports/diagnostic_native_stderr.txt
& 'C:\Users\admin\AppData\Local\Programs\Python\Python313\python.exe' -B reports/diagnostics/additional_checks.py 1> reports/additional_stdout.txt 2> reports/additional_stderr.txt
```

The first exited 1 at checkpoint deserialization after the successful tests and focused environment/controller probes. Its complete stdout/stderr is retained. The native run exited 0; it loaded the checkpoint, completed 20 paired-initial-state inference comparisons and caught/logged the unavailable HTTP TestClient. Two errors intentionally triggered by diagnostic probes are captured rather than treated as unexpected script crashes. The additional checks exited 0; they call API handlers directly, use a controller spy only for reporting assertions, compare A* with BFS and verify historical artifacts. They were repeated once after fixing diagnostic-only list aliasing/newline comparison; only the final structured follow-up output is authoritative. No second training/test campaign is implied.

Initial read-only discovery commands included `git status --short`, `git rev-parse HEAD`, `git remote -v`, `git ls-files`, `git log --all --date=iso --format='%h %ad %s' -25`, `git log --all --stat`, `git show ab62bda -- src/dashboard/dashboard.py`, `git ls-tree -r HEAD README.md` and `git log --all -- README.md`. The latter README queries returned no local file/history. `rg --files -g AGENTS.md -g '!node_modules' -g '!.git'` found no file (exit 1). `rg --files` with `.venv/.git/.idea/.pytest_cache/__pycache__` exclusions enumerated application files. `Get-Content` read every Python source/config/requirement file with one-based line numbers. Results CSVs and all report JSON evidence were read back. Model ZIP metadata was decoded and the native PPO was loaded without saving.

Python `-B -c` probes used `importlib.util.find_spec` and `importlib.metadata.version` for dependencies across the existing virtual environment and Python 3.10/3.12/3.13 installations. The venv was empty of application packages; Python 3.10 matched pinned core packages; Python 3.13 matched checkpoint packages; Python 3.12 supplied PDF generation/rendering. `where.exe python` and `where.exe pdftoppm` found none on PATH; `where.exe node` found Node; `where.exe dot` found no Graphviz. Listing the user home directory for ancestor instructions was access-denied; no application check depended on it and no permission escalation was needed. No dependency was installed.

The SB3 source inspection command was:

```powershell
& 'C:\Users\admin\AppData\Local\Programs\Python\Python310\python.exe' -B -c "import inspect;from stable_baselines3.common.buffers import RolloutBuffer;from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm; print(inspect.getsource(RolloutBuffer.compute_returns_and_advantage)); print(inspect.getsource(OnPolicyAlgorithm.collect_rollouts))" 1> reports/evidence/sb3_rollout_source.txt 2> reports/evidence/sb3_inspection_stderr.txt
```

It exited 0. Source confirms timeout terminal-observation bootstrapping and GAE. PNG result artifacts were visually inspected with the image viewer. PDFs use existing ReportLab and PDFium because Poppler is absent; PDF text/layout checks and rendered-page inspection are recorded by the quality-control script.

Document-generation iteration was confined to reports: the first math-rendering pass reported seven unsupported unbraced-expression errors (exit 0); explicit LaTeX braces resolved all eleven equations. The first PDF build then exited 1 because table-of-contents anchor IDs changed between layout passes. Resetting anchor IDs per pass resolved it. Subsequent builds succeeded. Page-flow/contents spacing was refined after visual inspection to remove unnecessarily sparse intermediate pages. These were document-generation defects, not changes to application behavior or test results.

Document-generation commands, all output confined to reports, are:

```powershell
& 'C:\Users\admin\AppData\Local\Programs\Python\Python310\python.exe' -B reports/diagnostics/render_math_assets.py
& 'C:\Users\admin\AppData\Local\Programs\Python\Python312\python.exe' -B reports/diagnostics/build_reports.py
& 'C:\Users\admin\AppData\Local\Programs\Python\Python312\python.exe' -B reports/diagnostics/quality_control.py
git status --short --untracked-files=all
```

## 13.3 Evidence file map

| Evidence | Supports |
| --- | --- |
| `repository_inventory.json`, `REPOSITORY_INVENTORY.md`, `tracked_inventory.txt` | Complete application/local-artifact inventory, imports, symbols and source spans |
| `git_history.txt`, `ignored_artifacts.txt` | Four local commits and exclusion of current artifacts |
| `runtime_versions.json`, `runtime_versions_native.json` | Separate test and artifact-native execution stacks |
| `pytest.txt`, `pytest.xml` | Six actual test outcomes and warning summary |
| `diagnostic_checks.json`, parent stdout/stderr | API/environment/controller checks and reproduced exceptions |
| `additional_checks.json` | Direct API/spy/timer/BFS/history verification |
| `checkpoint_archive.json`, `checkpoint_loaded.json` | Historical training stack, settings, network and optimizer |
| `existing_results_analysis.json` | Recomputed old metrics and NPY summaries |
| `seeded_checkpoint_diagnostic.json` | New inference-only diagnostic, all seeds/scenes/action counts |
| `sb3_rollout_source.txt` | Installed pinned SB3 GAE and rollout/timeout handling |
| `preservation_before.json`, `preservation_after.json`, `preservation_check.json` | All 68 original tracked/artifact hashes unchanged after diagnostics |
| `quality_control.json`, `generated_files.json`, `final_git_status.txt` | Final document checks, output inventory and reports-only Git changes |
| `pdf_qa/` | Rendered pages/contact sheets used for visual inspection |

## 13.4 Claim-to-evidence traceability

| Major claim | Direct support / epistemic status |
| --- | --- |
| Plans do not determine simulated tasks | Executor lines 105-136; environment reset lines 278-282; controlled invariance diagnostic. Verified |
| Observation aliases task/timer state | Environment observation lines 225-246; two explicit equal-observation probes. Verified |
| Carrying is partly observable | Active picked task adds dropoff channel, lines 238-242. Source-derived; not wholly absent |
| Dynamic probability is global per step | One random comparison at environment line 172; candidate generation lines 174-188. Source-derived |
| No learned world model | PPO-only training lines 85-99, actor/critic checkpoint, complete source inventory. Verified absence within inspected repository |
| Original PPO does not outperform A* | All three CSVs and recomputation. Descriptive result; not paired causal superiority proof |
| New PPO stalls/collides | Seeded diagnostic action counts and event metrics. Verified for one model, 20 scenes |
| Empty-path and zero-retry crashes | Tracebacks at rule_based line 79 and recovery line 69. Reproduced |
| Callback omits vector slots | Training lines 44-53 and synthetic four-slot input. Verified |
| Dashboard bypasses orchestrator | Imports/function body and headless loop instrumentation. Verified computation; browser UX untested |
| Recovery retries new scenes | Recovery lines 62-64 -> executor reset line 136. Source plus direct handler retry |
| Wrong API agent label | API restore line 234 before label line 236; direct spy with False override returns rl. Verified |
| Checkpoint stack mismatch | ZIP system_info versus requirements, pinned-load traceback and native successful load. Verified |
| Driving/world-model relevance is foundational | Comparison to absent state/dynamics/prediction/safety components and external literature. Explicit reasoned assessment |

## 13.5 External source verification

All cited paper metadata were checked on primary arXiv records; the report avoids unverified leaderboard figures. Report 06 provides exact titles/authors/years/links for eleven selected papers. Official SB3 2.3.2 documentation was checked separately from installed source and checkpoint SB3 2.8.0 evidence. Public ISO descriptions support only the conceptual standards discussion.

Simulator documentation and code-license pages were checked on official HighwayEnv, CommonRoad, SUMO, MetaDrive and CARLA sources, linked near claims in report 05. CommonRoad's JavaScript tool page and some older docs/GitLab URLs were inaccessible; official GitHub/getting-started sources supplied the narrower verified statements. A Windows guarantee for the entire CommonRoad ecosystem was not established. CARLA's legacy documentation redirected to the current UE5/1.0 guide; conflicting old requirements were not silently mixed. No simulator was locally installed or benchmarked.

The remote project README was assessed at its public main URL on the audit date, not treated as a local tracked file. No BMW internal system details, unpublished performance, exact job criteria or personal authorship claims were inferred from it. World Action Model terminology is explicitly nonuniform; the forward-model proposal is not presented as a completed joint WAM/VLA.

## 13.6 Quality-control gate and unresolved limits

The automated final gate validates all local source citations and line spans, required chapter names, 75 numbered questions, fenced blocks, chapter integration, PDF text/pages, mathematical-asset rendering and preservation hashes. Generated Mermaid is preserved in Markdown; the PDFs include compact vector summaries rather than screenshots of source code. Equations are rasterized at high resolution for reliable glyph rendering. A printed table of contents and PDF bookmarks support navigation.

Visual QA renders every PDF page, creates contact sheets, checks text/figure boundaries and inspects representative full pages for tables, equations, diagrams and Q&A. Machine checks cannot prove every research argument; claims were also reviewed against the unchanged source and actual logs. Final QC evidence states measured results, not a claim of universal correctness.

Remaining blockers/limits: native HTTP TestClient lacks httpx; no optional LLM invocation; no browser UI validation; no training reproduction; no driving-simulator installation or real hardware; no world-model implementation; no permission to fix source. These do not prevent completing this analysis/documentation task. Source defects remain deliberately unfixed and are prioritized for a separate approved development task.
