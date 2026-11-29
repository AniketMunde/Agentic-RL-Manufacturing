# Manufacturing research framework - Phase 1

A validated grid-world research foundation with explicit manufacturing missions,
A* navigation, deterministic scenario replay and shared API/UI/CLI execution.
This is a simulation prototype, not production robotics or autonomous-driving safety software.

## Supported runtime

Use Windows x64 CPython **3.10.11**. Core NumPy/Gymnasium/SB3/Torch versions remain
the original declared versions. `requirements.txt` lists direct dependencies;
`requirements.lock.txt` pins the verified Windows/Python 3.10 dependency closure.
No installation or upgrade was performed during rehabilitation.

```powershell
py -3.10 -m venv .venv-phase1
.\.venv-phase1\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv-phase1\Scripts\python.exe -B -m pytest
```

The original `.venv` is empty of application dependencies. Rehabilitation was
tested using the existing base Python 3.10.11 installation. Creating/installing a
fresh environment is a setup instruction, not an installation claimed as completed.

## Grounded missions

Locations live in `config.yaml`. Example:

```text
Move item A from Storage A to Assembly B
Move item B from Warehouse D to Inspection C with priority 3
```

Separate multiple instructions with semicolons or newlines. Unknown names,
malformed commands, invalid coordinates and unreachable static scenarios raise
explicit errors. A command's resolved pickup/dropoff is the mission actually run.
Benchmark random tasks are a separately labeled scenario operating mode.

## Execution and validation

```powershell
py -3.10 -m uvicorn src.api.main:app
py -3.10 -m streamlit run src/dashboard/dashboard.py
py -3.10 experiments/run_evaluation.py --scenario scenarios/v2/development/development-v2-100.json --controllers astar
py -3.10 -B -m pytest
```

The API exposes `/health`, `/plan`, `/run_episode` and `/evaluate`. The dashboard,
API and evaluator all delegate to `ExecutionService` / `RolloutRunner`. Run outputs
use unique directories under `runs/phase1/`; original `results/` and `models/` are
never overwritten. Requesting PPO requires a compatible checkpoint manifest.
An unavailable/incompatible checkpoint is an explicit error unless the caller
sets `allow_fallback=true`; requested/effective controllers and the reason are logged.

## Historical baseline and observation break

The original PPO is a **historical unsuccessful controller**, not an accepted
navigation model. It used a four-channel observation and a separate Python 3.13
training stack; it cannot be loaded into observation v2. Original artifacts and
the audit remain in place and are also hash-preserved in
`artifacts/historical_v1/snapshot.zip` (excluded from Git to avoid a 29 MB duplicate).
The small baseline manifest lists every archive member and SHA-256.

Full observation v2 provides active goals, task order/status/priority, remaining
budget, separate occupancies/timers and the fixed future birth schedule to all
controllers equally. This is a **schedule-aware deterministic benchmark**, not
a prediction model. Partial mode intentionally masks timers/schedule. See
`reports/rehabilitation_phase1/DOMAIN_AND_OBSERVATION_CONTRACTS.md`.

## Scope boundaries

PPO training is disabled during Phase 1. The test suite constructs an **untrained**
MultiInputPolicy only to verify observation/forward compatibility and forbids
`PPO.learn`. No world model, driving simulator or extra LLM framework was added.
Recovery is bounded deterministic wait/replan/invalidate/fallback/abort within the
same mission; it is not learned adaptation. The frozen bank has separate development,
training, validation and final-test roles; actual final-test-bank scenarios were
not executed during Phase 1.

See `reports/rehabilitation_phase1/PHASE1_ACCEPTANCE_REPORT.md` for measured gates,
tests and limitations, and the Phase 2 proposal for work requiring further authorization.
