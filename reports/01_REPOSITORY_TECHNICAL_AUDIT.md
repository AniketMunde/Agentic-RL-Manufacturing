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
