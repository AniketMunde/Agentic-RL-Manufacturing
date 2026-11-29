# 7. Proposed action-conditioned world-model architecture

**Status: proposed future functionality only. No model, dataset, planner or application change in this chapter has been implemented.** Diagnostic scripts in this audit inspect the existing system; they are not the extension.

## 7.1 Research question and prerequisites

Can an action-conditioned learned world model improve navigation, failure recovery and decisions under dynamic environmental changes compared with model-free PPO and classical planning?

First repair task/observation/controller contracts and establish reproducible scenes. Otherwise a model can appear better simply because it sees a true target that PPO lacks or because its controller avoids a known baseline bug. Keep a frozen original checkpoint as historical evidence; compare new methods against a repaired/retrained PPO baseline only in a future approved experiment.

Start with a **fully observed structured grid**. Expose robot position, active pickup/dropoff target, carrying/task status, remaining step budget, static/dynamic occupancy and, in an oracle variant, timers. Add deliberate partial observability as a separate experiment using a history encoder. Do not silently give a learned planner hidden simulator state that its comparison policy cannot access.

## 7.2 Dataset collection and schema

Record every pre-action and post-action transition, not just terminal summaries:

```text
run_id, episode_id, scenario_id, split_id, generator_version, seed
policy_id, policy_checkpoint_hash, policy_action_probability (if available)
observation_t, action_t, reward_t, observation_t_plus_1
terminated, truncated, collision, task_status_before, task_status_after
active_task_id, steps_remaining, intervention_or_failure_id
optional privileged simulator_state and exogenous_event_id (for diagnostics)
```

Store `terminated` and `truncated` separately; retain terminal observations before auto-reset and never pair an old action with the next episode's initial observation. Time-align action a_t with the transition from o_t to o_{t+1}. Privileged fields are labels/diagnostics unless explicitly permitted in a full-state experiment; do not leak them into an observation-only model at test time.

Collect from random actions for action diversity, A* for successful routes, the existing PPO for stall/collision modes, and mixed policies with occasional interventions to cover near-obstacle/wait/recovery states. Random actions alone waste samples; A* alone excludes failure states and many counterfactual actions. Proposed pilot: collect 20k-50k transitions, inspect coverage, then scale only as needed. A uint8 `(10,10,4)` observation pair needs about 800 bytes per uncompressed transition before metadata; 50k pairs are about 40 MB, versus about 160 MB as float32. These are arithmetic storage estimates, not collected data.

Split by entire episode and scenario/layout family before creating sliding windows, e.g. 70/15/15 train/validation/test groups. The percentages are a proposed starting point, not statistically optimal fixed requirements. Keep all alternate action branches from the same base scene in one split to avoid leakage. Reserve additional layouts/dynamics ranges for OOD testing; use validation only for hyperparameters and freeze test access. Preserve collection-policy and scenario strata to detect coverage imbalance.

## 7.3 Observation encoder: start simply

| Encoder | Strength | Cost/limitation | Proposed role |
| --- | --- | --- | --- |
| Flattened MLP | Small, easy to debug, strong fixed-grid baseline | No translation bias; fixed shape | First baseline for explicit state or 400-cell input |
| Small CNN | Local spatial structure and shared filters | Need goal/status/time context and careful decoding | First grid model: two 3x3 conv layers (16 then 32 channels), small 64-dimensional latent |
| Transformer | Flexible tokens, long-range/entity interactions | Data/compute/regularization overhead on a tiny grid | Defer until interactions/variable entities justify it |

A suggested CNN encodes a channel-first version of the **new documented observation**, then concatenates explicit task/time context and projects to 64 dimensions. For a first transition unit test, even an MLP over `(x,y,goal,occupancy,status,time)` is simpler. Compare against the analytic mover and a persistence predictor before making representation-learning claims. Avoid a large generic visual backbone for binary maps.

## 7.4 Dynamics variants and order of implementation

Begin with an MLP taking `[z_t,one_hot(a_t)]`, with two 128-unit layers and multi-head prediction. This architecture is a testable proposal. Train deterministic motion/task heads first with dynamic spawning disabled. If exact motion cannot be learned, investigate indexing/action alignment and label definitions before adding depth.

Next add probabilistic dynamic-occupancy prediction. A categorical robot-position head, occupancy logits and Bernoulli collision/task/terminal heads support appropriate likelihood losses. A one-step feedforward model is not sufficient for hidden timers/order; either reveal those inputs in the full-state variant or use GRU memory for the POMDP variant. LSTM offers similar recurrent capacity with additional gates; a GRU is a reasonable smaller first temporal model. A Transformer is warranted only if long histories/interactions yield a measured benefit. A probabilistic recurrent latent-state model can combine a deterministic recurrent state with stochastic latent variables, but adds inference/training complexity and should follow clear baselines.

Known robot motion should remain an analytic comparison, not something the study claims is novel. A hybrid residual model can retain known geometry/motion and learn uncertain occupancy evolution. Ensembles (e.g. three independently trained small models initially) can expose disagreement; choose their number after timing/calibration tests, not by claiming a fixed ensemble ensures safety.

## 7.5 Prediction heads and loss

| Prediction | Target/loss | Critical caution |
| --- | --- | --- |
| Next robot position | Categorical over N^2 cells; cross entropy | Exact position accuracy and displacement legality matter |
| Future occupancy | Per-cell Bernoulli/BCE; separate static/dynamic layers | Static-copy dominance can hide failure on rare dynamic cells |
| Dynamic-cell birth/expiry | Probabilities per cell and/or lifetime class | Random births are not deterministically predictable |
| Collision | Bernoulli probability; BCE plus Brier/calibration evaluation | Class imbalance; accuracy alone is misleading |
| Task stage/completion | Status classification and active-task update | Identity/order must be represented explicitly |
| Reward | Scalar regression, or derived exactly from event heads | Known reward rule is a stronger consistency baseline |
| Termination | Successful-completion probability | Do not merge success with timeout; timeout follows known clock |
| Latent consistency | Predict encoder target latent with suitable normalization | Avoid collapsed representations; validate decoded task behavior |

\[
\mathcal{L}=\lambda_x CE(\widehat x_{t+1},x_{t+1})
+\lambda_o BCE(\widehat O_{t+1},O_{t+1})
+\lambda_c BCE(\widehat c_t,c_t)
+\lambda_q CE(\widehat q_{t+1},q_{t+1})
+\lambda_r(\widehat r_t-r_t)^2
+\lambda_d BCE(\widehat d_t,d_t).
\]

Choose and report loss weights on validation data; normalize quantities and inspect per-head metrics so occupancy cannot overwhelm task/collision learning. Known reward can instead be computed from predicted events, eliminating an inconsistent independent reward head. For long horizons, add teacher-forced and free-running multi-step losses with explicit boundary masks. Distinguish rollouts under ground-truth actions from rollouts under planner-chosen actions.

## 7.6 Planning options

Five discrete actions give `5^H` sequences, so exhaustive search becomes expensive rapidly. Start with random shooting over, for example, 128 sequences and horizon 8; these are proposed pilot settings, not measured optimal values. Batch model rollouts on CPU, time them and cap decision latency. Add A*-suggested sequences and wait/detour patterns so random search is not needlessly weak.

Beam search retains top partial sequences, offering structure but risking premature pruning of initially costly good routes. Discrete cross-entropy search updates categorical action distributions toward elite candidates, which may collapse onto a poor mode if uncertainty is ignored. Continuous CEM becomes natural only after introducing steering/acceleration. MPC is the receding-horizon execution scheme that can wrap any of these optimizers. Latent-space planning is the representation used for prediction; it is not an alternative search algorithm by itself.

Score progress, completion and time while constraining known collisions and penalizing predicted risk/uncertainty. One candidate objective is:

\[
J(A)=\frac{1}{K}\sum_{j=1}^{K}\sum_{k=0}^{H-1}\gamma^k\widehat r^{(j)}_{t+k}
-\beta\sum_k\widehat p(C_{t+k}|A)
-\eta\,\mathrm{Disagreement}(A)+\gamma^H V_f(\widehat z_{t+H}).
\]

Collision cost may already be inside predicted reward; an added risk term must be identified as an intentional extra objective, not silently double-counted. Compare all methods under the same external evaluation reward. A chance constraint such as `P(any collision within H)<=alpha` is only as reliable as calibration and dependence modeling; summing marginal probabilities is at best a union bound, not exact joint risk. Use known geometric rejection for currently occupied cells and report unavoidable/newly spawned hazards separately.

## 7.7 Closed-loop pseudocode

```python
# Proposal only: absent from the current application.
obs, info = env.reset(options={"scenario": frozen_scenario})
belief = encoder.initialize(obs)
while not finished:
    candidates = optimizer.propose_actions(history, horizon=H)
    predictions = dynamics.rollout(belief, candidates, ensemble=True)
    feasible = monitor.filter_known_violations(candidates, predictions)
    if not feasible:
        action = fallback.choose_minimum_risk_action(obs, info)
    else:
        action = optimizer.select(feasible, task_cost, uncertainty_cost)[0]
    next_obs, reward, terminated, truncated, next_info = env.step(action)
    logger.record(obs, action, reward, next_obs, terminated, truncated, next_info)
    belief = encoder.update(belief, action, next_obs)
    monitor.compare_prediction_with_observation(predictions, next_obs)
    obs, info = next_obs, next_info
    finished = terminated or truncated
```

```mermaid
flowchart TD
  DATA[Mixed-policy transition dataset] --> FIT[Train encoder and action-conditioned dynamics]
  OBS[Actual observation and history] --> ENC[Encode or update belief]
  ENC --> CAND[Generate candidate sequences]
  FIT --> PRED[Predict futures and uncertainty]
  CAND --> PRED
  PRED --> SCORE[Known constraints plus task and risk scores]
  SCORE --> CHOOSE[Select first action or fallback]
  CHOOSE --> ENV[Execute one action in true environment]
  ENV --> OBS
  ENV --> LOG[Record actual result and prediction error]
```

Existing PPO runs one feedforward prediction per action without explicit future rollout/search. The proposal evaluates alternatives through learned dynamics, then grounds itself in a new actual observation. A model can improve prediction but still worsen control by hallucinating shortcuts; planner outcomes and model exploitation must be tested.

## 7.8 Proposed file structure and contracts

```text
src/scenarios/schema.py                 Scenario, TaskPlan, failure/termination schemas
src/scenarios/generator.py              split-aware layouts and exogenous events
src/controllers/interface.py            act/reset contract, effective controller identity
src/rollout/runner.py                    canonical UI/API/CLI execution and logging
src/world_model/data.py                  grouped trajectory dataset and boundary masks
src/world_model/encoder.py               MLP/CNN and optional recurrent belief
src/world_model/dynamics.py              action-conditioned transition/ensemble
src/world_model/heads.py                 occupancy/position/task/collision prediction
src/world_model/train.py                 supervised dynamics training, manifests
src/planning/shooting.py                 batched candidate generation/scoring
src/planning/mpc.py                      first-action execution/replanning
src/safety/monitor.py                    known constraints, uncertainty and fallback
experiments/compare_controllers.py       frozen scenarios and equal information
experiments/evaluate_predictions.py      open-loop horizons and calibration
tests/test_transition_alignment.py       terminal/reset boundaries
tests/test_planner_contracts.py          controls, constraints and logged outcomes
```

Reuse the existing environment initially after approved fixes, metric conventions where appropriate, A* search and PPO integration. Replace duplicate rollout loops and extend metrics rather than treating the old dashboard as the research engine. Keep datasets/checkpoints/results versioned by hashes and run manifest. A successful first deliverable is a small predictive model with honest held-out behavior, including a negative outcome if analytic planning remains better.
