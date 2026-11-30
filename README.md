# Agentic RL Manufacturing

A research framework for grounded manufacturing missions, classical path planning,
and reproducible reinforcement learning. The project investigates whether user
instructions can determine an executable robot mission and whether learned
navigation can be evaluated fairly against interpretable classical controllers.

## Current scientific status

**PHASE 2 PILOT PARTIALLY ACCEPTED — FURTHER DIAGNOSTICS REQUIRED.**

The completed CPU pilot studied **simplified Stage 1 single-goal navigation on an
empty 4×4 grid**. The item is already carried at initialization. Pickup discovery,
obstacles, temporary blockages and multiple tasks are absent from this trained task.

| Training seed | Selected validation success | Selected checkpoint step |
| --- | ---: | ---: |
| 101 | 100% | 16,384 |
| 202 | 100% | 12,288 |
| 303 | 90% | 16,384 |
| Mean across three seeds | **96.7%** | — |

Each policy used the same 100 validation missions. This does not constitute 300
independent scenarios. The preregistered acceptance criterion required **every
seed to reach at least 98% success**. Seed 303 missed that threshold, so Stage 2
training did not start. Its ten failures were collision-free oscillatory timeouts.

| Stage 1 baseline | Validation success |
| --- | ---: |
| Random actions | 46% |
| Always stay | 0% |
| Greedy goal-directed heuristic | 100% |
| A* | 100% |

Actual training collected **73,728 environment transitions**, or 24,576 per seed.
PPO did not outperform A*, the full manufacturing curriculum has not been trained,
and no learned world model has been implemented. The complete preserved research
workspace passes **131 regression tests**, with 19 warnings. The publication copy
passes **130 portable tests**; its one private-archive preservation test is explicitly
skipped by default and also passes when the original archive is supplied.

This is the sanitized `release/phase2` snapshot. Read the
[publication and provenance notes](publication/PUBLICATION.md) before interpreting
historical reports or their original file hashes.

![Stage 1 learning curves](reports/rehabilitation_phase2/plots/success.png)

See the [acceptance report](reports/rehabilitation_phase2/PHASE2_ACCEPTANCE_REPORT.md),
[validation results](reports/rehabilitation_phase2/PPO_VALIDATION_RESULTS.md),
[failure analysis](reports/rehabilitation_phase2/POLICY_FAILURE_ANALYSIS.md), and
[protocol deviation](reports/rehabilitation_phase2/PROTOCOL_DEVIATIONS.md). The latter
documents a redundant Stage 2 seed-list annotation error; Stage 1's list matches
exactly, and Stage 2 PPO was never run.

## Environment, observations and actions

The general manufacturing configuration is a 10×10 grid with 15 static obstacles,
three ordered pickup/delivery tasks and a 200-step budget. These defaults differ
from the trained 4×4 pilot. Tasks specify identity, item, endpoints, priority and
status. Pickup/delivery occur on arrival: this is navigation and task progression,
not physical manipulation. Static layouts must connect all required endpoints.

Observation v2 is a Gymnasium Dict of float32 tensors bounded by [0, 1]. For grid
dimensions R×C, N tasks and nominal horizon H:

| Key | Shape | Information |
| --- | --- | --- |
| `grid` | `(R, C, 8)` | Static/dynamic occupancy, lifetime, robot, pickup, drop-off, active target and pending pickups |
| `tasks` | `(N, 9)` | Normalized endpoints, priority, status and active flag |
| `context` | `(8,)` | Carrying, progress, remaining budget, priority, elapsed time and observation mode |
| `schedule` | `(H, 4)` | Future obstacle birth, position and lifetime in full mode |

Actions are `0=up`, `1=down`, `2=left`, `3=right`, `4=stay`. Reward v1 logs time
−0.1/action, collision −5/event, pickup +1 and delivery +10 separately.

Temporary obstacles use exogenous schedules generated before execution, independent
of the policy. Full mode gives all comparable controllers the same public future
schedule: it is a **known-schedule benchmark**, not learned prediction. Partial
mode hides timers/schedules and intentionally introduces partial observability.
The pilot uses full mode without dynamic events. See the
[observation contract](reports/rehabilitation_phase1/DOMAIN_AND_OBSERVATION_CONTRACTS.md).

## Canonical execution and controllers

```text
instruction -> PlannerAgent -> validated TaskPlan -> explicit Scenario
CLI / FastAPI / Streamlit -> ExecutionService -> RolloutRunner
RolloutRunner -> controller -> environment -> StepRecord -> EpisodeResult
```

`RolloutRunner` defines common initialization, action selection, task progression,
costs, recovery, boundaries and trajectory semantics. Planner, Executor, Evaluator,
Recovery and Orchestrator are software components, not independently learned agents.

The planner resolves named locations from `config.yaml` into actual task coordinates.
Unknown locations, malformed commands and unreachable static missions raise explicit
errors. Recovery preserves the original mission, robot state, progress and all costs;
it can wait, invalidate/replan, explicitly switch controllers, or abort. It does not
count a fresh random scene as repair and is not learned adaptation.

A* uses cardinal unit-cost moves and a Manhattan heuristic. It replans from the
actual observation and distinguishes reached goal, route, temporary blockage,
unreachable route and invalid scenario. BFS diagnostics validate shortest paths
on 150 seeded rectangular maps.

PPO uses Stable-Baselines3 `MultiInputPolicy`, flattened Dict features, and separate
two-layer 64-unit tanh actor/critic branches. The pilot has 305 features and 47,878
parameters; the larger default manufacturing input has 218,118 parameters. Pilot
settings include four CPU vector environments, 128 rollout steps per slot, batch
size 64, ten epochs, learning rate 0.0003, gamma 0.99, GAE lambda 0.95, clip range
0.2, entropy coefficient 0 and target KL 0.03.
The [frozen protocol](reports/rehabilitation_phase2/protocol_v1.json) defines all
conditions, including the absorbing finite-budget training adapter.

Requested/effective controllers, checkpoint hashes and fallback reasons are explicit.
Pure PPO results prohibit A* fallback. Curriculum checkpoints are rejected by the
general manufacturing API/dashboard because their initialization/contracts differ.

## Installation and execution

Verified runtime: **Windows x64, CPython 3.10.11, CPU**. Direct dependencies are in
`requirements.txt`; `requirements.lock.txt` records the verified dependency closure.
Fresh-machine installation and other operating systems have not been validated.

```powershell
git clone https://github.com/AniketMunde/Agentic-RL-Manufacturing.git
cd Agentic-RL-Manufacturing
git switch release/phase2
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
```

Use the virtual environment's Python for the following commands. No cloud GPU or
LLM service is required.

```powershell
# FastAPI: interactive documentation at http://127.0.0.1:8000/docs
.\.venv\Scripts\python.exe -B -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# Streamlit: run in another terminal
.\.venv\Scripts\python.exe -B -m streamlit run src/dashboard/dashboard.py
```

Endpoints are `/health`, `/plan`, `/run_episode` and `/evaluate`. Example body for
`POST /run_episode`:

```json
{
  "command": "Move item A from Storage A to Assembly B",
  "controller": "astar",
  "seed": 0,
  "max_steps": 200,
  "allow_fallback": false
}
```

Other grounded missions include `Move item B from Warehouse D to Inspection C with
priority 3`. Separate multiple instructions with semicolons or newlines. Random
benchmark tasks are a separate operating mode. Streamlit displays the actual mission,
grid, actions, task progression, recovery, collisions, effective controller and result.
Headless AppTest and an actual Chrome A* mission run were validated; this was not a
trained PPO dashboard demonstration.

## Reproducible scenarios, evaluation and tests

`scenarios/v2/` preserves the original 64-scene bank. `scenarios/phase2_v1/` contains
820 definitions across five stages: 80 debugging, 500 validation, 120 final-ID and
120 distribution-shift scenarios. Final bank contents are **withheld**; their
identities/hashes remain in frozen manifests. The old bank likewise withholds its
16 final-test files. No final bank was executed. Stage 1 splits start–goal pairs; Stage 2
hash-partitions mission triples; later stages separate wall-layout families. Different
seeds alone are not treated as proof of independence.

```powershell
# Evaluate an existing development scenario through the canonical runner
.\.venv\Scripts\python.exe -B experiments/run_evaluation.py --scenario scenarios/v2/development/development-v2-100.json --controllers astar

# Generate a fresh bank without replacing frozen evidence
.\.venv\Scripts\python.exe -B experiments/create_scenario_bank.py --output runs/reproduced_scenarios_v2

# Reproduce all four Stage 1 baseline scores without weights or training
.\.venv\Scripts\python.exe -B experiments/reproduce_baselines.py --stage 1 --role validation

# Publication suite: 130 portable passes and one explicit private-archive skip
.\.venv\Scripts\python.exe -B -m pytest src/tests -q
```

Original full research verification: **131 passed, zero failures/errors/skips,
19 warnings**. Actual publication-worktree verification: **130 passed, one explicit
private-archive skip, zero failures/errors, 19 warnings**. With the optional original
archive, all **131 pass** in the publication worktree as well. Tests
cover transitions/rewards, task grounding, observations, replay, A*/BFS correctness,
same-mission recovery/costs, HTTP isolation, dashboard consistency, provenance,
curriculum separation, shaping arithmetic, budgets and authorization guards. Unit
tests forbid `PPO.learn`.

The `private_archive` test retains all original byte-hash assertions. Owners of the
unchanged private research checkout can supply
`--research-archive="<PRIVATE_RESEARCH_CHECKOUT>"` to run it. Incompatible-checkpoint
HTTP/UI tests use deliberately invalid synthetic temporary files, never distributed
weights. Public bank tests validate every public scenario and confirm held-out files
are absent while checking their manifest identities/hashes. These coverage differences
are documented in [TESTING.md](publication/TESTING.md); no learning result is recomputed
or redefined by these publication adaptations.

Controllers use paired scenarios, equivalent information/budgets and common external
success, completion, collision, timeout and step metrics. Action distributions,
oscillation and latency accompany reward curves. Checkpoints are selected only on
validation; repeated selection and three seeds limit statistical claims. New results
use exclusive run directories and never overwrite historical CSV/NPY/checkpoints.

| Material | Directory |
| --- | --- |
| Environment, controllers, agents, API and dashboard | `src/` |
| Evaluation/training entry points and generation | `experiments/` |
| Typed serialized scenario banks | `scenarios/` |
| Phase 1 acceptance and contracts | `reports/rehabilitation_phase1/` |
| Phase 2 protocol, results and limitations | `reports/rehabilitation_phase2/` |
| Compact metrics and checkpoint provenance | `reports/rehabilitation_phase2/evidence/` |
| Learning, collision, completion, reward and optimizer plots | `reports/rehabilitation_phase2/plots/` |

## Checkpoints and training reproduction

All 21 pilot checkpoints remain local. Three selected files are approximately624kB
each. Their compact manifests and SHA-256 hashes are in
[`selected_checkpoint_manifests.json`](reports/rehabilitation_phase2/evidence/selected_checkpoint_manifests.json).
A redistribution license has not been confirmed, so weight publication is not enabled
by this preparation. The historical PPO v1 policy was unsuccessful and is incompatible
with observation v2; it is not a current accepted model.

The exact recipe is `reports/rehabilitation_phase2/protocol_v1.json`, SHA-256
`0f53198170519155515789e5478af8ba2b0eb18aa554188afdd875816d3e5f91`.
It specifies seeds101/202/303, 24,576 actual transitions per seed and validation every
4,096 transitions. Locked dependencies, generator definitions, source hashes and
manifests record the remaining reproduction inputs.

The guarded entry point is `experiments/run_training.py`, requiring `--config`,
`--phase2-authorization` and `--protocol-sha256`. Its default invocation refuses to
train. The original pilot is closed; additional learning requires a separately
authorized protocol/budget. Existing campaign directories cannot be reused to
silently overwrite outputs. No training is part of repository publication.

## Limitations and future research

- Only simplified Stage 1 PPO navigation was trained. The all-seed98% criterion
  failed; pickup/delivery, obstacles, dynamics and multiple tasks remain untrained.
- Seed303 can oscillate without staying or colliding. Zero collisions alone is
  not successful navigation.
- Full mode reveals future blockage schedules; no unknown-event prediction claim
  follows from that setting.
- Larger-grid shift definitions change the fixed flattened input shape. No shift
  performance has been established.
- Empty layouts share topology, validation is reused for selection, and only three
  training seeds were studied. Historical failure causes remain unisolated.

The next proposed study changes one factor, such as potential-based reward shaping
or entropy regularization, under a matched-seed protocol. Successful pickup/delivery,
static-layout, dynamic-blockage and multi-task studies would precede a confirmatory
benchmark. Action-conditioned world models and autonomous driving are **future
research directions only**. No robot hardware, production-readiness or automotive
safety claim is made.

## Publication and licensing boundaries

Virtual environments, caches, IDE files, raw run logs, preservation archives,
review-render images and model weights remain local. Historical evidence retains
its original hashes. Machine-specific evidence requires privacy review of both the
current tree and its Git history before publication.

No project-wide redistribution license is currently declared. Third-party packages
retain their own licenses. The audited Stable-Baselines3 excerpt's MIT license and
upstream notice are reproduced in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
