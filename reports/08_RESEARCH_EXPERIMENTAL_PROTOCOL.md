# 8. Research experimental protocol

**Status: proposed study; no new model training or extension implementation occurred.** The numbers in the protocol are planning targets and decision rules, not achieved performance.

## 8.1 Hypotheses and negative results

H1: action-conditioned prediction improves short-horizon robot/event prediction over persistence and action-agnostic prediction on held-out scenes. H2: using those predictions in a fixed-compute planner improves task success/recovery or reduces collisions versus equal-information model-free PPO in dynamic or uncertain scenes. H3: the learned planner may approach but need not surpass a planner using true dynamics. H4: calibrated uncertainty improves selective fallback under distribution shifts, potentially at a progress/latency cost.

The null and scientifically valuable alternatives are explicit: A* may remain superior in deterministic known grids; an analytic mover plus temporal occupancy model may outperform a fully learned transition model; improved one-step accuracy may not improve closed-loop control; uncertainty may be uncalibrated OOD; a larger model may add latency without benefit. Report those outcomes and diagnose coverage/model/planner limitations rather than tuning on the test set until a win appears.

## 8.2 Baselines and what each establishes

| Baseline | Purpose and controls |
| --- | --- |
| Repaired snapshot A* | Cost of classical reactive path planning using common observation/goal information; canonical controller shared across interfaces |
| Time-expanded or lifetime-aware planner | Strong classical baseline when temporary occupancy has predictable timing; prevents claiming learning is necessary for temporal planning |
| PPO, multiple trained seeds | Model-free learned control with same observation/task distribution; frozen historical model remains a separate diagnostic artifact |
| Learned model + fixed planner | Main method; compare same horizon/candidate budget against true and ablated models |
| Analytic motion + learned occupancy | Tests whether learning simple known ego dynamics adds value |
| Persistence / action-agnostic dynamics | Tests whether action-conditioned transition learning beats copying static scenery or exploiting action correlations |
| Optional PPO proposal + world-model scoring | Tests whether learned policy proposals improve search efficiency; report added training/compute |
| Optional true-dynamics oracle + same search | Bounds model error under a fixed optimizer/compute budget; does not imply a globally optimal policy |
| Privileged full-state planner | Quantifies information advantage; label separately from equal-information comparisons |
| Random/wait policy | Sanity check reward scales, event rates and ability to progress |

An oracle that accesses full hidden timers/future events is a different information regime from an oracle that only uses correct stochastic dynamics. Distinguish them. Never give the main method future random seeds/events while denying them to competitors and call the comparison fair.

## 8.3 Scenario controls and split design

Serialize start position, static map, task list/order, step budget, observation rules and dynamics version. Store a difficulty label and reachability facts. Pre-generate candidate exogenous block birth/lifetime events indexed by scenario/time/cell, applying the same documented validity rule to all policies. If ego-dependent exclusion changes realized occupancy, report this policy dependence; matching every realized block is impossible without changing the environment's semantics. For interactive traffic, fix exogenous actor parameters/seeds but let the same response policy react to ego behavior.

Separate environment-generation, policy-initialization, exploration, dataset-shuffle and model-training seeds. Proposed initial study: five independently trained seeds per learned method and 100 common test scenarios, with a smaller pilot for compute estimation. Stratify test difficulty and freeze manifests before selection. Do not infer sample independence from 500 rollout rows when many share the same trained policy or scenario. Repeatability of one seed does not establish robustness.

Train/validation/test split is by complete scenario and episode, not shuffled adjacent transitions. Hold out layout families and task combinations, not merely trajectories from the same map. OOD ranges must be chosen in advance and include at least one type of shift not used for hyperparameter selection. Classify unreachable scenarios separately from reachable ones; either include a known distribution of infeasible tasks with an appropriate failure objective or exclude them by a predeclared generator rule for **all** methods.

## 8.4 Experiment matrix

| Condition | Controlled change | Question / failure trace |
| --- | --- | --- |
| Static grid | Dynamic probability 0; paired reachable scenes | Can every method solve the basic known problem? Is model learning unnecessary here? |
| Temporary blocks | Spawn rate/lifetime ranges, fixed event generation | Does short-horizon prediction improve wait-versus-detour? |
| Unseen layouts | Disjoint topology/layout families | Does a fixed-grid model memorize positions? |
| Higher density | Predeclared obstacle-density bins with reachability checks | How do success and decision time degrade? |
| Stochastic transitions | Controlled slip/action-failure probability | Is uncertainty calibrated and action-conditioned? Proposed change, absent now |
| Partial observation | Local occupancy/history with hidden actor state | Does recurrence help beyond a memoryless method? Goal knowledge must remain equal |
| Unexpected failure | Inject block or actuator fault at a fixed stage/time | Does recovery preserve and complete the same task? |
| Long horizon | Longer routes/task chains, fixed budget accounting | Does compounding error lead to optimism or repeated replanning? |
| OOD dynamics | Held-out lifetime/slip/traffic-response ranges | Can uncertainty/fallback detect and handle shift? |

Do not change density, observation and reward simultaneously in the first experiment. Begin with one controlled factor, then a limited factorial study of meaningful interactions. Keep reward/terminal definitions identical when comparing algorithms on a condition. A modified environment is a new benchmark version, not a continuation of the old CSV experiment.

## 8.5 Open-loop prediction metrics

For teacher-forced one-step tests, feed actual observations/history and the recorded action. For free-running H-step tests, feed model predictions forward under the **same specified action sequence**; report horizons 1, 3, 5, 10 and 20 when episode length permits. Mask after true terminal boundaries and report the effective sample count by horizon. Do not compare different action sequences and attribute all error to dynamics.

| Metric | Definition and reason |
| --- | --- |
| Robot next-position accuracy | Fraction of exact correct next cells; include illegal-move frequency |
| Occupancy IoU | TP/(TP+FP+FN), per dynamic layer and horizon; define empty-union case and aggregate convention |
| Collision prediction | Precision/recall, PR-AUC, Brier score and reliability bins; overall accuracy hides rare collisions |
| Multi-step state error | Grid distance or metric trajectory displacement versus horizon; show tails, not only means |
| Task/event prediction | Status-transition accuracy, pickup/delivery F1 and terminal precision/recall |
| Reward error | MAE/MSE and event consistency; compare against known reward formula |
| Distribution quality | Negative log likelihood/proper scores, coverage of prediction sets and sharpness |
| Uncertainty usefulness | Error-risk versus retained coverage, OOD detection with realistic negatives, calibration before/after shift |
| Action sensitivity | Matched-state counterfactual branches; compare predicted ordering and realized action effects |

Static occupancy dominates the grid. Report moving/new/expired cells separately; a persistence predictor can achieve high overall pixel accuracy without anticipating any change. Calibration is confidence matching empirical frequency, not just low average error or ensemble disagreement. Multi-modal forecasts should reward covering plausible alternatives without rewarding arbitrarily diffuse predictions.

## 8.6 Closed-loop planning metrics

Success is all assigned deliveries within the common budget; report success for every sampled episode, including failures. Collision metrics include events per episode, per action and probability of any collision, with comparable exposure. Grid collision events are attempted blocked moves, not physical crash severity. Task completion fraction counts deliveries; also record pickups, partial-progress stages and timeouts.

For path efficiency, compare successful path length/time with a well-defined oracle: static shortest path under the same fixed task order for static scenes, or a time-aware oracle under matching event knowledge in dynamic scenes. Report success jointly with efficiency; conditioning only on successes can favor a controller that fails hard cases. Count waits separately from moves and report deadline completion. Recovery success must preserve original scenario/task identity, use a fixed post-failure budget and include total attempts/steps/latency. Resetting to a new scene is not a recovery success.

Measure decision latency median/p95/p99, total wall time, model parameter count, dataset collection interactions, training time and peak memory on identified hardware. Warm up, control Torch thread count/device and batch size, include candidate generation/rollout/scoring, and separate UI animation time. A reported mean without tail latency is insufficient for a control loop. No such latency benchmark was executed in this audit.

## 8.7 Statistical analysis

Use paired per-scenario differences, not differences between unrelated scene means. Report Wilson intervals for simple binomial success proportions as descriptive summaries; with clustered seeds/scenarios, use a hierarchical or cluster bootstrap rather than treating every rollout as independent. Bootstrap learned-policy seeds and scenario groups, report 95% intervals and disclose small-cluster limitations. For paired binary outcomes consider McNemar's test under its assumptions; paired permutation tests can evaluate scalar differences. Multiple metrics/conditions require predeclared primary outcomes and multiplicity handling for confirmatory claims.

Show raw per-seed values, effect sizes and intervals even if a p-value is not significant. Statistical significance is not practical relevance or automotive safety assurance. Five policy seeds is a practical pilot recommendation, not a power calculation; revise study size after measuring variance and the smallest meaningful effect without using the final test set.

## 8.8 Ablations and model exploitation

Remove action conditioning, temporal memory, uncertainty penalty and model-predictive replanning one at a time. Compare full-state versus observation-only access, analytic versus learned ego motion, one-step versus multi-step loss, random versus A*/mixed data, dataset size and planner horizon/candidate budget. Hold optimizer and compute fixed when isolating dynamics model quality; separately chart performance versus compute for complete systems.

Inspect planner-selected imagined trajectories with unusually high value and their realized counterparts. A planner can actively seek model errors. Track prediction discrepancy under executed actions, novelty of visited states, constraint interventions and repeated oscillation/stall cycles. Evaluate a fallback using the same external metric and count its cost; a method that succeeds by silently delegating every decision to A* has not established learned-planner benefit.

## 8.9 Acceptance criteria and stopping rules

Engineering gate: valid schemas, no terminal/reset mixing, deterministic replay under declared conditions, baseline edge cases passing, and exact effective-controller provenance. Prediction gate: action-conditioned model beats persistence/action-agnostic baselines on relevant dynamic/event metrics across validation seeds and does not rely on privileged leakage. Planning gate: a predeclared primary success/risk metric has a practically meaningful paired improvement with an interval excluding no benefit, while meeting a declared laptop latency budget (pilot target p95 <=100ms, to be measured).

A useful pilot effect threshold might be five percentage points in success or a meaningful collision reduction at matched success/latency; these are proposed targets, not universal research standards. If differences are smaller, uncertain or negative, report them. Do not claim safety from zero observed collisions: even under independent trials, the approximate 'rule of three' upper 95% event-rate bound is 3/n, and real scenario dependence can make that estimate inappropriate. Never use an underpowered toy study as a road-risk estimate.

Publish a run manifest with code commit, configuration hash, data/split hashes, model hash, interpreter/dependency versions, hardware and seed roles. Save full trajectories and failure categories. Freeze the protocol before the final test; document deviations explicitly. A careful negative result identifying when learned prediction does not improve known-grid planning can be more scientifically credible than a fragile headline improvement.
