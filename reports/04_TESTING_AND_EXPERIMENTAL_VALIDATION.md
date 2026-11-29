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
