# Manufacturing simulation and controller evaluation

A local research application for ordered material pickup and delivery on a canonical grid simulator. It combines classical navigation, scoped reinforcement-learning experiments and inspectable predictive planning with a React engineering interface.

This project does not establish autonomous-driving, physical-robot, multi-agent reinforcement-learning or foundation-model capabilities. The 3D view visualizes the same recorded grid states; it adds no physics or control logic.

## Architecture and capabilities

React/TypeScript (Vite, Tailwind, Router, TanStack Query, Recharts) provides Overview, Mission Control, Predictive Planning, Model Evaluation and Diagnostics. SVG and React Three Fiber/Three.js share one canonical playback cursor. FastAPI exposes isolated mission execution and read-only evidence. The Python environment owns actions, rewards, ordered tasks, temporary obstacles and termination. Streamlit remains the legacy research interface.

A* is the operational default for statically reachable supported grid missions. Accepted PPO Stage 1/2 is limited to its frozen4x4 curriculum, observation contract, initialization and local checkpoints. Deterministic MPC is a partial6x6 development reference; risk-aware probabilistic MPC remains experimental. Unsupported model/grid combinations fail explicitly; no hidden fallback is enabled.

The industrial demonstration is one recorded16x16 A* mission with four tasks, storage barriers, transport corridors and canonical temporary obstacles. It completed all four tasks in 98 transitions. Loading it performs no additional simulation. It is separate from benchmarks and establishes neither industrial scalability nor physical validity.

![Industrial2D](reports/phase5/screenshots/industrial-2d.png)
![Industrial3D](reports/phase5/screenshots/industrial-3d.png)

## Install and start locally

Tested with Python 3.10.11, Node 24.19.0 and existing pinned Python dependencies; Node 22.12+ is needed for the frontend build. From the repository root in PowerShell:

```powershell
$py310 = "$env:LOCALAPPDATA/Programs/Python/Python310/python.exe"
& $py310 -m pip install -r requirements.txt
cd frontend
npm.cmd ci
npm.cmd run build
cd ..
.\start-local.ps1 -Python $py310
```

Open http://127.0.0.1:8010. The launcher serves the built React app and API from one loopback Uvicorn process. It checks dependencies, the build and port availability, then verifies API health. Ctrl+C gracefully stops that foreground server; unrelated processes are never terminated. Use `-Port 8020` or `-CheckOnly` as needed. If PowerShell policy blocks script execution, run `& $py310 -B -m src.api.launch` directly. No global execution-policy change is required.

For frontend development only: start `& $py310 -m uvicorn src.api.main:app --host 127.0.0.1 --port 8010` with the Python interpreter, then run `npm.cmd run dev` in frontend (port5173). The production-build launcher above does not require the Vite server. Legacy UI: `python -m streamlit run src/dashboard/dashboard.py --server.address 127.0.0.1 --server.headless true --server.port 8505`.

Mission execution finishes before recorded playback starts. Play/pause, step, reset, speed and timeline change only the viewed frame. Current playback state, final outcome, requested/effective controller and next-mission configuration are distinct. WebGL absence falls back to 2D; forecasts are labeled separately from observations and execution.

## Research questions and findings

The studies ask whether neural navigation transfers across layout families, whether learned transition models improve on statistical forecasts, and whether uncertainty-aware planning adds decision value relative to inexpensive classical navigation.

Stage 3 PPO, behavior cloning and DAgger did not meet transfer acceptance. The independent-head action-conditioned world model failed its engineering gates. A temporal GRU did not establish added predictive value over empirical age hazard. Structured reconstruction and autoregressive engineering checks passed, but rule-derived mechanical validity is not learned prediction success. Phase 4 probabilistic-planning decision-value acceptance remains FAIL.

Final independent partial6x6 evaluation (48 missions per controller):

| Controller | Success | Collisions/mission | Mean external reward | p95 action ms |
| --- | ---: | ---: | ---: | ---: |
| A* |48/48|0.042|11.952|0.533|
| Greedy |9/48|48.104|-242.835|0.765|
| Deterministic MPC |48/48|0.062|11.846|10.274|
| Risk-aware MPC |48/48|0.104|11.538|213.668|

All six accepted Stage 1/2 PPO profiles completed their 24 compatible protected final-ID missions each. These are separate curriculum results, not evidence for Stage 3 or larger-grid transfer. Classical A*/greedy alone used compatible protected5x5 shift scenarios; fixed4x4 PPO was excluded. On the separate protected10x10 full-information bank, A* completed 16/16 and greedy 2/16. Incompatible banks were preserved; no observation resizing or planner adaptation was introduced.

The one-shot final study used 560 controller-scenario runs, 9,710 simulator transitions and 134.91 seconds. Configurations, identities, metrics and scenarios were frozen before execution. Per-condition results, median/p95 latencies, computational counts, Wilson intervals and paired scenario-bootstrap differences are in reports/phase5/metrics.json and benchmark.csv. The protocol is reports/phase5/protocol.json. Zero observed success differences do not establish population equivalence or reliability. Small banks, short horizons, finite particles and misspecified hazards limit inference; action timings are local measurements, not real-time guarantees.

A* remains the default because it completed supported missions with fewer collisions and substantially less computation. No acceptance threshold was changed and no final evaluation was repeated or tuned.

## Reproduction and tests

```powershell
& $py310 -B -m pytest -q
cd frontend
npm.cmd run validate
npm.cmd run test:browser
```

Tests prohibit neural learning. The private checkout includes historical artifacts required by the complete scientific regression. A sanitized release intentionally excludes raw datasets, checkpoints and private Git ancestry; its default Python tests cover the self-contained runtime/contracts and the README documents that narrower scope. Accepted PPO and learned-checkpoint views are explicitly unavailable without their original local artifacts. A* missions, the recorded demonstration, statistical planning and published evidence remain usable.

Final evaluation is one-shot: `experiments/run_phase5.py prepare` freezes definitions; `benchmark` refuses completed/reserved budgets; `demo` refuses another recording. Use the preserved protocol/results for verification, rather than rerunning protected banks to seek favorable scores. Historical exclusion checks used existing private manifests and geometric-equivalence checks; the frozen final definitions and compact results are retained.

## Release and deployment limits

The local release candidate uses verified public-base ancestry and an allowlisted snapshot, excluding private historical objects, machine paths, credentials, node_modules, virtual environments, caches and unlicensed raw artifacts. No push or cloud deployment occurs. Inspect RELEASE_MANIFEST.json in the release candidate for exclusions and reproduction scope.

The app has no authentication or production security claim and binds to loopback by default. Chrome browser acceptance does not certify every browser, native Windows scaling or hardware configuration. Third-party notices are retained, including frontend/THIRD_PARTY_NOTICES.md.

Original project source is licensed under the [MIT License](LICENSE), copyright (c) 2026 Aniket Munde. Third-party components retain their respective licenses and attribution requirements; see THIRD_PARTY_NOTICES.md and frontend/THIRD_PARTY_NOTICES.md, including the disclosed MPL and CC-BY dependencies.

On 2026-12-04 the project owner confirmed ownership and MIT publication rights for the original source and the inherited models/ppo_manufacturing.zip checkpoint, generated through the owner's PPO training in the custom manufacturing simulator using Stable-Baselines3, rather than downloaded externally. This is an owner attestation, not provenance inferred from the training script. The checkpoint remains only in pre-existing public history: the release tree and newly introduced objects exclude weights and private experimental datasets. No history was rewritten. See RELEASE_MANIFEST.json for the confirmation and exclusions, and [RELEASE_NOTES.md](RELEASE_NOTES.md) for v1.0.0 release notes.

### Sanitized candidate test scope

Default pytest in this candidate selects self-contained environment, contract, execution, HTTP, final-evidence and release-integration tests via pytest.ini. Historical research tests are preserved as source but require excluded private datasets/checkpoints/Git references; they are not represented as a passing full scientific suite here. No weights are downloaded automatically. Accepted PPO is visibly unavailable until matching authorized checkpoints/manifests are supplied locally.
