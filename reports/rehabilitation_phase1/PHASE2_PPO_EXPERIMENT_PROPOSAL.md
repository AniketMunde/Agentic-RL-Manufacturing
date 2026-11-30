# Phase 2 PPO experiment proposal - not executed

## Authorization and prerequisites

This is a proposal only. Phase 1 explicitly disables training. Starting Phase 2
requires new authorization and a small reviewed change enabling a versioned,
manifest-writing training entry point. Do not train into the original model path,
resume the historical controller as if compatible, alter original results, or add
a learned world model/driving simulator under this proposal.

First require accepted gates A-I, preserved historical hashes, frozen scenario
splits, supported dependency specification and a single canonical execution runner.
Keep the historical unsuccessful controller as an archived negative result. An
untrained v2 forward test establishes input compatibility only, not learning success.

## Questions and hypotheses

H1: an explicit active goal and task/budget state eliminate the old observation
ambiguity and make the task learnable for a feedforward policy. H2: corrected logging
reveals exploration collapse, collision cost and success-event frequency across all
vector slots. H3: if PPO still underperforms A*, the known-grid task may not justify
learning; characterize that result rather than weaken the baseline. H4: curriculum
or demonstration warm starts may improve exploration, but must be evaluated as
separate interventions with matched data/compute accounting.

Full mode is schedule-aware and deterministic given a scenario; partial mode hides
timers/future births. Train/evaluate these as separately labeled regimes, with equal
information for policy and classical controller. Do not attribute an advantage from
future-schedule access to learned prediction. Neither mode constitutes a learned
world model.

## Diagnostic baselines before PPO tuning

- Repaired observation-only A* using the same full/partial contract and canonical runner.
- Wait and random-action policies, to calibrate no-progress and collision-heavy returns.
- Untrained PPO, evaluated only as a random-initialization reference, not an accepted model.
- PPO with goal/budget features versus a separately versioned observation ablation,
  if that ablation is needed to test H1; do not load v1 weights into v2 inputs.
- Optional A* imitation initialization as a clearly separate method with demonstration
  collection cost recorded. No new RL algorithm is required merely to obtain a win.

## Staged learning study

1. **Pilot task sanity:** one task, static connected layouts, fixed schema. Confirm
   the policy encounters pickups/deliveries and that actions/returns/flags align.
   Debug data/observation issues before changing rewards or increasing model size.
2. **Baseline PPO:** MultiInputPolicy with the retained learning rate .0003, gamma
   .99, GAE lambda .95 and declared SB3 rollout/minibatch defaults. Start with one
   training seed and a 50k-100k transition pilot; then decide whether a larger budget
   is justified. Every run writes its own checkpoint, configuration, schema and hash.
3. **Exploration study:** vary entropy coefficient over a small predeclared set
   (for example 0, .005, .01), keeping observations, reward v1 and budgets fixed.
   Log action entropy/histograms, collision attempts, task events and visitation.
4. **Curriculum intervention:** compare direct multi-task/dynamic learning with a
   documented static/single-task curriculum. Count all curriculum interactions.
   Avoid adding several interventions simultaneously.
5. **Replicated comparison:** if pilots work, train five independent seeds with a
   fixed selected configuration, proposed budgets 200k-500k transitions per seed,
   and paired held-out validation scenes. This is an estimate to refine from timing,
   not a claim those budgets will solve the task.
6. **Frozen final evaluation:** only after selection, opt into a final-test bank.
   The present 16 scenes are small; consider a separately versioned larger layout-
   family split before confirmatory claims. Never tune on final-test scores.

## Reward investigations

Retain reward v1 as the baseline: -.1 time, -5 collision, +1 pickup, +10 delivery.
Standing still for 200 steps costs -20, while repeated collisions add large cost.
Successful collision-free three-task return is 33-.1T. Waiting can be preferred to
unsuccessful exploration even though successful efficient behavior has higher
undiscounted return. The old observation defect, sparse discovery, small budget and
entropy settings are competing explanations; no single cause is proven.

Do not accept a new reward merely because it improves PPO relative to A*. If needed,
propose `reward_v2_experimental` separately, stating a hypothesis such as denser
goal-directed exploration through potential-based shaping, assumptions about the
potential/terminal boundary, and event/cycle tests. Evaluate every method against
unchanged external success/risk/efficiency metrics and report each component. This
phase accepts no reward revision and runs no such experiment.

## Monitoring and stopping criteria

Record per-vector-slot return, length, success, pickups/deliveries, collisions and
termination reason; global timesteps and checkpoints must be versioned. Add PPO
entropy, value loss, explained variance, policy/value losses, approximate KL and
clip fraction from the actual SB3 logger. Log scenario/seed roles and retain failure
trajectories. A low collision rate with zero task progress is not success.

Predeclare a pilot stopping rule: stop and diagnose after repeated validation
windows with no pickups/deliveries, persistent extreme action concentration, nonfinite
losses, invalid observations or numerical explosions. Do not call stable waiting
convergence. Use a fixed maximum interaction/time budget, not open-ended tuning.
Best-model selection must use validation only and preserve all evaluated checkpoints.

## Evaluation and negative results

Use paired scenarios with equal initial conditions, public information, budgets,
event semantics and reward definitions. Report task success/completion, collision
events per episode/action, timeouts, wait fraction, path efficiency, recovery costs,
decision latency and total training interactions/wall time/memory. Include per-seed
outcomes and confidence intervals accounting for seed/scenario clustering. Distinguish
multiple episodes of one policy from independent training runs.

If A* remains superior, determine whether PPO lacks exploration, representational
capacity or useful task justification. If different observation modes change the
conclusion, report the information regime. No result here establishes physical
robotics/driving performance, a predictive model or automotive safety.

## Laptop compute estimate

Use CPU, small flattened MLP branches, two to four serial vector slots and no image
backbone or cloud GPU. The pilot should time a short authorized rollout/update run
and extrapolate conservatively; **no training-time measurement exists from Phase 1**.
Reserve approximately several hours for setup/debugging and potentially hours to
days of CPU pilot/replication time, depending on actual throughput. Measure peak
RAM and use a 1-2 GB working-memory target for the small study, subject to validation;
Torch installation size and UI/test overhead are separate. Reduce trial count or
budget rather than silently dropping seed replication or mislabeling a pilot as a
complete benchmark. Phase 2 must record measured throughput before committing to
the full five-seed campaign.
