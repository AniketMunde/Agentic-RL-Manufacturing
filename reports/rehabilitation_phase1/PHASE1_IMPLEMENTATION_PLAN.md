# Phase 1 implementation plan

Scope: historical preservation and core correctness only. No PPO training, world-model implementation, driving simulator, historical-output overwrite, history rewriting or remote push.

1. Preserve the original commit, runtime, source, all original artifacts and complete audit under artifacts/historical_v1; verify every hash. Reproduce defects in a new evidence directory. Create rehabilitation/phase1 branch.
2. Introduce validated typed domain objects, configurable location grounding, explicit scenario modes, deterministic serialized exogenous schedules and a versioned observation contract.
3. Retain A* search but expose structured search outcomes and use one observation-based action-selection implementation. Build a canonical runner with complete reward/trajectory/provenance accounting and state-preserving deterministic recovery.
4. Route execution adapters, offline evaluation, FastAPI and Streamlit through that runner. Reject incompatible models or report explicitly authorized fallback. Isolate requests.
5. Repair vector callback accounting and validate an untrained PPO model's input/forward contract, without calling learn. Establish grouped scenario roles and unique run outputs.
6. Run behavioral regressions, real HTTP integration, headless Streamlit tests, preservation checks and dependency/import validation. Record gates A-J and a Phase 2 proposal without executing it.

Development runtime candidate: existing Python 3.10.11 and pinned NumPy/Gymnasium/SB3/Torch versions, with already installed httpx 0.28.1 for actual HTTP tests. Historical checkpoint remains tied to its separately documented Python 3.13 stack and is incompatible with observation v2.
