# 11. Research and development roadmap

All development below is **proposed**. This audit authorizes documentation and reports-only diagnostics; it did not authorize source fixes, retraining or overwriting experiments. Time estimates assume focused part-time work on a normal laptop and familiarity with Python/PyTorch. They are planning estimates, not guaranteed delivery dates.

## 11.1 Plan A: one-week interview preparation

Goal: accurately explain and defend the existing project, reproduce its limits and present a precise research direction. Estimated effort: **20-28 hours**; no model training required.

| Day / effort | Task and dependencies | Deliverable and validation | Risk / research value |
| --- | --- | --- | --- |
| 1 / 3h | Read reports 01-02 with all 22 source files; draw actual flows | Annotated source map; explain ignored plans and UI/backend separation without notes | Mistaking intended architecture for actual behavior; builds ownership |
| 2 / 4h | Trace controlled reset/collision/pickup/delivery; inspect POMDP counterexamples | Hand-computed reward trace and observation table checked against diagnostics | Hidden task order easily overlooked; strengthens formulation |
| 3 / 4h | Derive PPO ratio/GAE, inspect saved network and hyperparameters | Explain actor/critic, 57,344-step count, sampling versus deterministic prediction | Memorizing terminology without derivation; establishes RL fluency |
| 4 / 3h | Read saved CSV/NPY and validation logs | Reproduce aggregate arithmetic; distinguish original versus new diagnostic | Overclaiming fairness/convergence; builds experimental honesty |
| 5 / 4h | Read selected world-model papers and design one small experiment | One-page research question, model schema, primary metric and strong baselines | Conflating joint WAM/VLA/forward prediction; clarifies research gap |
| 6 / 3-5h | Practice 30s/2m/5m explanations and challenging questions | Timed recorded practice, identify unsupported claims and weak derivations | Unknown original coding-agent provenance; answer honestly |
| 7 / 2-5h | Mock technical interview, focus on failures and study limitations | Ten-minute technical walkthrough plus defensible next-step protocol | Too much presentation polish; prioritize depth |

Claims can be corrected immediately in interview notes and CV wording you control; modifying repository README/source is a separate approved task. Acceptance: explain the true pipeline, derive the reward/PPO examples, discuss six passing tests versus reproduced defects, distinguish model-free policy from world model, and propose an experiment that can fail honestly. If time is scarce, prioritize these before learning every advanced paper detail.

## 11.2 Plan B: four-week technical extension

Goal: a reproducible grid-world action-conditioned prediction and planning study. Estimated effort: **70-100 hours**. Prerequisites: approval for application changes, frozen baseline artifacts and a deliberately selected dependency environment.

| Week / effort | Tasks and dependency order | Expected deliverables | Validation / principal risk |
| --- | --- | --- | --- |
| 1 / 18-24h | Explicit Scenario/TaskPlan; active goal/time observation; consolidate controller loops; fix empty path/cache/retries/labels; versioned evaluator | Correctness patch, shared rollout runner, typed termination/controller metadata, baseline manifest | Regression cases cover reproduced defects; same input yields same intended task. Risk: schema change invalidates old policy; label it historical |
| 2 / 16-24h | Freeze grouped splits, collect mixed random/A*/PPO trajectories, inspect action/event coverage; implement persistence/analytic motion baselines | Dataset schema and manifest, coverage plots, one-step baseline report | No reset-boundary or split leakage; exact analytic transition checks. Risk: dataset lacks success or rare hazards |
| 3 / 20-28h | Train small MLP/CNN transition model; add probabilistic occupancy/events; compare one-step and free-running horizons | Versioned predictive model, per-head accuracy/calibration, failure examples | Beat relevant trivial predictors on held-out validation; no predictive claim if static copying dominates. Risk: POMDP aliasing/model collapse |
| 4 / 16-24h | Fixed-budget random shooting/MPC; paired A*/PPO/model/oracle evaluation; limited essential ablations | Reproducible closed-loop comparison, latency distribution, negative-result discussion | Same information/reward/budget; trajectories retained; test set frozen. Risk: model exploitation or insufficient compute for multiple seeds |

If five training seeds cannot fit the budget, reduce model/scenario complexity and call results a pilot; do not silently replace seed replication with many episodes from one policy. Reserve a held-out final test. Research value: isolate whether predicting uncertain occupancy helps wait-versus-detour and same-scene recovery, rather than trying to beat A* on known deterministic motion.

## 11.3 Plan C: three-month research prototype

Goal: a small driving-inspired predictive planning system with uncertainty and closed-loop evaluation. Estimated effort: **180-260 hours** over twelve weeks, conditional on Plan B correctness. No physical robot/vehicle or expensive cloud GPUs is required for this state-based scope.

| Period / effort | Tasks | Dependencies / deliverables | Validation / risks / value |
| --- | --- | --- | --- |
| Weeks 1-2 / 30-40h | Finish scenario/evaluator contracts and strong grid baselines; approve/pin driving platform pilot | Plan B core; reproducible benchmark harness | A*/analytic/reference checks; risk inherited defects; foundation for trustworthy comparisons |
| Weeks 3-4 / 30-40h | Roads, lanes, intersections, signal/priority rules, scripted actors; choose compact observation/history | Documented operating domain and scenario bank | Rule checks and actor-state traces; risk scope creep; isolates interaction difficulty |
| Weeks 5-6 / 35-50h | Bicycle dynamics, footprint collisions, control/steering-rate limits; analytic controller/MPC baseline | Unit/trajectory reference checks, continuous-control interface | Time-step sensitivity and braking/turn tests; risk treating kinematics as full vehicle physics |
| Weeks 7-8 / 30-45h | Collect trajectories; train probabilistic/recurrent dynamics or residual occupancy predictor | Grouped data splits, uncertainty/calibration report | Multi-horizon and action-sensitivity tests; risk hidden-state ambiguity and poor coverage |
| Weeks 9-10 / 30-45h | Predictive planner and runtime monitor; disturbance/recovery scenarios; uncertainty/fallback ablations | Closed-loop controller, intervention logs and latency profile | Same-domain classical/model-free/oracle comparison; risk overconservative stalling/model exploitation |
| Weeks 11-12 / 25-40h | Held-out/OOD study, multiple seeds, failure taxonomy and manuscript-style report | Frozen test results, reproducibility package and limitations | Paired effects/intervals, no selective exclusion; risk underpowered comparisons; strongest research deliverable |

Continuous PPO would require a new policy/action-space design and separate training, not reuse of the old five-action checkpoint. A compact state model plus sampling-based planner can precede any learned continuous policy. For Windows, test a selected HighwayEnv release or small CommonRoad toolchain in an isolated environment; defer CARLA unless sensor fidelity becomes a necessary research question and resources are available.

## 11.4 Stop, simplify and advance criteria

Do not advance to driving visuals if tasks, splits or controller identity are still ambiguous. If a small model cannot predict deterministic motion, debug data/action alignment before increasing architecture size. If prediction is accurate but planning is poor, compare the same planner with true dynamics. If A* or analytic MPC wins, report the conditions and isolate uncertainty/interaction factors rather than weakening the baseline. If latency misses the declared budget, shorten horizon, reduce candidates, use structured proposals or simplify representation and measure the tradeoff.

The desired output is scientific depth: precise questions, controlled evidence and known failure boundaries. Dashboard enhancements, multi-agent branding and large-model integration should be optional consequences of a validated research need.
