# Scenario and evaluation protocol

## Frozen scenario bank

`scenarios/v2/manifest.json` contains identities, relative paths, exact seeds,
scenario SHA-256 and the declared roles below. `experiments/create_scenario_bank.py`
refuses to replace an existing directory. During initial schema review, operating-
mode metadata was finalized before freeze; no geometry/task/seed/budget/event
condition changed. `freeze_scenario_bank.py` is one-shot and refuses an already
frozen bank. No actual final-test-bank scenario was executed in Phase 1.

| Role | Size | Seeds | Permitted use |
| --- | --- | --- | --- |
| development | 8 | 100..107 | Debugging and behavior checks |
| training | 32 | 1000..1031 | Reserved as explicit examples/seeds; no training in this phase |
| validation | 8 | 2000..2007 | Future method selection only after training authorization |
| final_test | 16 | 3000..3015 | Frozen final evaluation; not reward/hyperparameter tuning |

These are small infrastructure splits, not a scientifically sufficient final sample
size or a newly validated learning dataset. Disjoint seeds do not prove disjoint
topologies or OOD generalization. Phase 2 should measure overlap/difficulty and
create a separately versioned larger layout-family split if the hypothesis needs it.
Do not silently relabel or replace the present held-out bank after inspecting scores.

## Scenario identity and replay

Each JSON record defines scenario/mission identity, rectangular grid, initial robot,
static obstacles, ordered task identities/items/endpoints/priorities, seed, budget,
observation mode/role, operating mode/command and exact dynamic events. The digest
is computed over canonical sorted JSON, not file whitespace. API and CLI runs log
that digest. An environment reset with an explicit scenario does not randomize it.
Snapshots additionally carry the exact scenario digest and support matching-state
continuation; a modified schedule with the same string ID is rejected.

The scenario's exogenous schedule contains global action indices, cell and lifetime.
Generation is independent of execution behavior; births do not resample to avoid
the current robot or task status. Thus identical action indices see identical
occupancy, even for different policies. A birth under the robot permits staying/
egress; entry is blocked. These intentional v2 conventions differ from historical
policy-dependent candidate sampling, so historical and v2 performance are not one
continuous experiment.

Full mode reveals the entire future schedule equally; it is a known-schedule
benchmark. Partial mode masks timers/schedule. Each result identifies schema/mode.
Do not compare an observation-only controller with a hidden-state planner without
an explicitly labeled oracle regime; no oracle is implemented in this phase.

## Common execution semantics

Evaluation calls `ExecutionService.evaluate` with the same Scenario objects and
controller list. Every controller gets copied/revalidated instances with the same
starting state, observation contract, budget, task sequence, event semantics and
reward v1. Each run owns its environment/controller. Returned comparisons include
scenario IDs/fingerprints and per-run requested/effective controller metadata.

An unavailable PPO request is an error by default. Authorized fallback is retained
under its requested label **with effective_controllers=['astar']**, complete reason
and checkpoint identity. It is not a PPO result and must not be used as evidence
that PPO equals A*. A paired fallback test verifies metadata/trajectory equality
only to validate plumbing, not to compare learning algorithms.

Run outputs are exclusive UUID directories under `runs/phase1/` (or an explicitly
provided output root). Each contains `scenario.json`, `result.json` with complete
trajectory, and `run_manifest.json` with schema, reward/controller/configuration,
runtime/dependency and source-hash provenance. No original CSV/NPY/checkpoint name
is reused. Metrics reject missing task denominators or inconsistent success flags.

Recovery stays in one run and one original mission. Wait/collision/replan costs
are included in the same totals and effective budget; success means original tasks
were completed, not that a replacement scene succeeded. A result distinguishes
success, nominal/effective budget truncation, structured recovery abort and
controller errors. Count every episode, including failures.

## Commands and actual Phase 1 use

```powershell
py -3.10 experiments/run_evaluation.py --scenario scenarios/v2/development/development-v2-100.json --controllers astar
```

The executed CLI smoke check used the already installed Python 3.10 executable and
an output root under this rehabilitation report's evidence directory. One development
scenario completed: three deliveries, 37 steps, zero collisions, reward 29.3. This is
an execution/integration check, not a new learning-performance study or generalization
claim. All test fixture comparisons use development/synthetic scenarios. The held-out
guard was tested with a small synthetic role-labeled fixture; this did not execute
the frozen bank's final-test scenes.

`--allow-final-test` is required to execute actual final-test records; it must be used
only for a frozen final evaluation after model/reward selection. No such invocation
occurred here. The training command remains disabled. New PPO training or World
Action Model development requires separate authorization.
