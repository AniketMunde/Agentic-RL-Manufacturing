# Architecture before and after

## Before: separate and inconsistent semantics

The old planner emitted string dictionaries, but Executor ignored them and reset
random tasks. Offline A* and incremental A* had separate loops; only the offline
loop handled empty paths and invalidation. API used global mutable environment and
controller flags. Streamlit had another loop, different defaults and no orchestrator
recovery. Recovery reran the command against fresh randomly sampled scenes. The
callback recorded only vector slot zero. Model-load errors could silently select A*.

These facts were checked against unchanged original source and reproduced in the
new Phase 0/1 evidence, not accepted solely from the old audit.

## After: one execution service and one rollout runner

```mermaid
flowchart TD
  Command[Instruction] --> Parse[Planner + external location registry]
  Parse --> Plan[Validated TaskPlan with coordinates and identities]
  Plan --> Scene[Validated instruction Scenario]
  Bank[Explicit benchmark Scenario bank] --> Scene
  Scene --> Service[ExecutionService: request-owned components]
  API[FastAPI] --> Service
  UI[Streamlit callback consumer] --> Service
  CLI[Offline evaluation and tests] --> Service
  Service --> Select[Controller selection + schema/hash validation]
  Select --> Runner[Canonical RolloutRunner]
  Runner --> Observe[Same declared observation for each controller]
  Observe --> Action[A* or compatible PPO]
  Action --> Env[One environment step]
  Env --> Record[Reward components + StepRecord + totals]
  Record --> Monitor[Failure-aware deterministic recovery]
  Monitor --> Observe
  Record --> Result[Typed EpisodeResult + full provenance]
  Result --> Save[Unique run directory]
```

`src/domain.py` owns validated data contracts. `src/scenarios.py` owns grounding
support, bounded connected layout generation, serialization and fixed exogenous
schedules. `src/env/manufacturing_env.py` owns transitions/rewards/observations.
`src/utils/path_planning.py` retains A* and adds structured search outcomes.
`src/rl/rule_based.py` selects actions exclusively from observations. It replans
from actual state on each action, eliminating the unconfirmed waypoint cache.

`src/execution.py` owns rollout initialization, selection, accounting, truncation,
failure checks, recovery integration and final construction. `src/recovery.py`
only chooses deterministic wait/invalidate/replan/fallback/abort decisions. It has
no reset call, alternate mission generation or learned adaptation. A bounded wait
consumes ordinary environment steps/reward and cannot extend the original budget.

`src/service.py` owns immutable-by-convention copied configuration, constructs new
components per run and saves the exact scenario/result/run manifest. The API
stores this configuration service, not a shared simulation. Request isolation
removes the need to temporarily mutate and restore a global `use_rl` flag.
Expected model errors are 409; invalid requests/domain input are 422. Unexpected
errors remain visible, while later requests get fresh components.

Legacy Agent classes are thin adapters. They do not implement independent episode
loops. `RuleBasedAgent.run_episode` is also an adapter to the canonical runner.
Offline comparisons replay the same serialized scenario; UI consumes StepRecords
and can show the actual mission, actions, progression, collisions and recovery.

## Deliberate compatibility breaks and limits

- Plans now return typed coordinate-bearing TaskPlan, not ungrounded dictionaries.
- Observation v2 is a Dict of grid/task/context/schedule arrays; old PPO cannot load.
- Old fresh-scene `RecoveryAgent.recover` is explicitly rejected. Recovery is supplied
  to the runner and stays inside the original mission.
- PPO requests default to explicit error when unavailable. Only an authorized and
  logged fallback can execute A*. In-memory unversioned PPO objects are rejected.
- Training construction is testable, but the training entry point refuses to train.
- This remains a single-robot grid prototype. No world model, driving system,
  production safety guarantee or new learning-performance claim was added.
