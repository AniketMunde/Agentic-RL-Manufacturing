# Agentic RL Manufacturing v1.0.0

An end-to-end manufacturing robotics simulation and research application, with a
FastAPI backend and an interactive React, TypeScript and Three.js frontend.

- Classical navigation and agent orchestration, PPO reinforcement learning, and
  behavior-cloning/DAgger imitation-learning experiments.
- Action-conditioned world-model research and uncertainty-aware predictive
  planning, with explicit controller provenance and unavailable-artifact states.
- Independent evaluation across 560 controller-scenario runs (9,710 simulator
  transitions). On 48 independent partial-observation missions per controller,
  A* and both MPC variants completed 48/48; greedy completed 9/48. A* remains the
  preferred operational controller for its collision and computation results.
- Five application workspaces, synchronized 2D/3D replay, a saved 16x16 four-task
  A* industrial demonstration, and a local application launcher.
- Frozen protocols, compact benchmark CSV/JSON, uncertainty estimates,
  reproducibility instructions, and five verified application screenshots.

## Validation scope

Reused Phase5 validation evidence: **232 tests** passed in the private research
suite; **97 self-contained Python runtime/contract tests** passed in the public
candidate. These are different scopes. The candidate also passed six frontend
unit tests, TypeScript/build checks and 15 actual Chrome tests. Publication
preparation changes licensing and documentation only; scientific benchmarks and
the complete regression suite were not rerun.

## Scientific limitations

Stage 3 PPO, behavior cloning and DAgger failed transfer acceptance. The
independent-head action-conditioned world model failed its engineering gates;
the temporal GRU did not establish added value over empirical age hazard.
Structured reconstruction/autoregressive checks do not establish learned-model
decision value. Probabilistic planning's added decision-value gate remains FAIL.
Accepted Stage 1/2 PPO results are limited to compatible curricula; their weights
are excluded and the public application explicitly reports them unavailable.
Small evaluation banks and local timing measurements do not establish general
reliability or real-time performance. This is manufacturing simulation, not
autonomous-driving validation, physical-robot validation or industrial deployment
readiness.

## License and contents

Original project source is MIT licensed, copyright 2026 Aniket Munde. The owner
also confirmed MIT redistribution rights for the original PPO checkpoint already
in inherited public history; that checkpoint is not restored to this release's
file tree. Third-party components retain their own licenses and notices, including
the disclosed MPL and CC-BY dependencies. Dependency binaries and datasets are
not bundled. No private research commits, additional raw checkpoints, private
experimental datasets, credentials, machine-specific paths, environments,
caches, node_modules or compiled frontend bundles are newly introduced.
