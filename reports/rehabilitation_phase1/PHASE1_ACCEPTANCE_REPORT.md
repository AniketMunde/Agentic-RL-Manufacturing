# PHASE 1 ACCEPTED

Scope: Phase 0 and Phase 1 only. Development branch: rehabilitation/phase1.
Baseline HEAD remains ab62bdaacfe5fe227d92769b406758b987884f82; changes are uncommitted
for review. No GitHub push or history rewrite occurred.

| Gate | Criterion | Measured status |
| --- | --- | --- |
| A | Historical preservation | PASS |
| B | Task grounding | PASS |
| C | Observation correctness | PASS |
| D | Classical controller correctness | PASS |
| E | Recovery correctness | PASS |
| F | Execution consistency | PASS |
| G | Controller transparency | PASS |
| H | Reproducibility | PASS |
| I | Regression testing | PASS |
| J | No unauthorized training | PASS |

## Evidence supporting acceptance

Historical preservation checked 203 original live files and all
264 archive members with no mismatch. Commands now execute their
resolved task coordinates; random benchmark missions are explicitly separate.
Observation v2 exposes goals, task sequence/status/priority and effective budget;
full/partial timer/schedule semantics are documented and tested. A* is retained,
with structured outcomes and one observation-based action method. The common runner
is used by API, dashboard, experiment evaluation and adapters. Deterministic recovery
preserves state/identity/progress and all costs. Requested/effective controllers,
fallbacks, hashes and changes are explicit; v1 models are rejected before load.

Final regression result: **103 passed, zero failures/errors/skips**.
Real ASGI HTTP/concurrency, actual uvicorn TCP requests and headless Streamlit tests
passed. Default-config PPO construction/forward succeeds with zero learning
timesteps; the training entry point refuses to train. Pip/dependency closure checks
pass in the supported existing Python 3.10.11 CPU runtime. The 64-scene bank has
frozen separate roles and hashes; no actual final-test-bank scene was executed.
The Phase 2 proposal was written but not executed.

## Dependency changes

No installation or upgrade. Retained the original core package pins; promoted the
already installed httpx 0.28.1 into direct test requirements; removed unused direct
vision/networkx/LLM-framework pins without uninstalling anything. Added an 87-package
Windows/Python-3.10 lock. Historical Python-3.13 checkpoint requirements remain
separate. This avoids forcing a large unnecessary Torch/runtime upgrade.

## Remaining limitations and boundaries

- No accepted v2 trained PPO model, policy improvement claim or world model exists.
- Recovery is a bounded deterministic policy, not learned adaptation or guaranteed repair.
- Full mode publicly reveals future births; it is a known-schedule benchmark, not
  realistic uncertain traffic or a demonstration of predictive learning.
- Partial mode is intentionally a POMDP; no memory model was added.
- Split seeds are disjoint, but the small bank does not establish OOD/layout-family
  independence or sufficient statistical power for future algorithm claims.
- A fresh-machine dependency installation and browser-based visual UI validation
  were not performed. Existing-runtime compatibility and headless UI behavior were
  validated directly; these limits are not silently represented as completed checks.
- No robot hardware, driving simulation, production readiness or automotive safety
  validation is claimed.

No critical Phase 1 gate remains blocked. Detailed commands/results, before/after
architecture, contract/replay semantics, file inventory and preservation hashes are
in this report directory. See evidence/final_worktree.json for exact created/modified
paths and Git statistics. Recommended next step: review the diff and the Phase 2
proposal; authorize a separate versioned PPO pilot only if its scope is desired.
Do not enable training automatically as a consequence of this acceptance.
