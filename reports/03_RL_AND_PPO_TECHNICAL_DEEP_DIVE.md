# 3. Environment, reinforcement learning and PPO

## 3.1 First-principles reinforcement learning

A policy is a rule for choosing an action from what the robot observes. During training, the robot tries actions, receives environment-defined rewards and updates its neural network to favor actions associated with better expected future return. PPO does not receive an A* route or task demonstrations. It must discover useful behavior through interaction. The environment knows the programmed physics, but those equations are not learned by the PPO model.

The discounted return from time t is `G_t = sum_{k>=0} gamma^k r_{t+k}`. A positive reward for delivery is valuable only if the agent reaches it; a collision-averse policy can instead learn to wait when discoveries are rare. Good training architecture and hyperparameters cannot compensate for an ambiguous task observation or inadequate exploration.

## 3.2 MDP definition grounded in the implementation

\[
\mathcal{M}=(S,A,P,R,\gamma),\qquad s_0\sim\rho_0.
\]

An appropriate simulator-level state includes `s=(robot_pos, static_obstacles, dynamic_blocks_with_lifetimes, ordered_tasks_with_status/priority/endpoints, current_task_index, step_count)`. Configuration parameters are fixed context. Python RNG state must also be saved to reproduce an exact computational continuation; in the probabilistic formulation, random draws are marginalized into P rather than exposed as observable state.

| Element | Actual definition |
| --- | --- |
| S | Discrete grid positions, finite task records, counters, and integer lifetimes; not the same as the observation tensor |
| A | `Discrete(5)`: 0 up, 1 down, 2 left, 3 right, 4 stay |
| P | Programmed update of lifetimes/spawn, deterministic bounded motion given updated occupancy, automatic interaction with the active task |
| R | Event reward: -0.1 every step, -5 per attempted collision, +1 active pickup, +10 active delivery |
| gamma | .99 in training configuration; not a parameter used by `env.step` |
| rho_0 | Private Python RNG samples robot, unique obstacles and task endpoints/priorities; excludes endpoints from obstacles and final robot location; tasks sorted by priority |
| Terminal | `current_task_index >= len(tasks)` after successful deliveries |
| Truncation | `step_count >= max_steps and not terminated`; configured horizon 200 |

The full simulator is a stochastic, single-controlled-agent, discrete-state/action process. With dynamic probability zero, transitions from a fixed complete state are deterministic, while resets remain randomized. A fully seeded program is computationally reproducible, but that does not make its intended probabilistic task model deterministic to a policy that lacks random outcomes.

There is no physically meaningful continuous state despite the observation's float32 dtype. Its values are binary indicators at discrete coordinates. There are no velocities, orientations, forces or other independently choosing robots. Several software classes do not turn it into multi-agent RL.

## 3.3 Observation and partial observability

`observation_space = Box(0,1,(N,N,4),float32)`; configured `N=10`, so one observation has 400 scalars (1,600 raw bytes). Source: `src/env/manufacturing_env.py:115-120` and `225-246`.

| Channel | Actual contents | Missing or ambiguous information |
| --- | --- | --- |
| 0 | Union of static obstacles and dynamic blocked cells | Type, age and remaining lifetime; transition predictability differs by type |
| 1 | Union of all pending pickup cells | Active pickup identity, priorities, order, multiplicity for duplicate coordinates |
| 2 | Current dropoff only when active task is picked | Pending task destinations and future dropoffs |
| 3 | One robot-position indicator | No velocity needed for present motion, but no explicit task ID or time budget |

Carrying status is **implicitly inferable**: a valid active picked task produces one dropoff cell in channel 2. It is not correct to say carrying is wholly absent. The current dropoff target is therefore available while carrying. Before pickup, several pending pickups are indistinguishable as to which one is actionable. Current task sequence and priorities remain hidden. An all-zero dropoff channel may mean pending tasks or no remaining tasks; task markers/context are needed to distinguish those cases. Episode time remaining is not encoded, even though it affects finite-horizon outcomes.

A concrete diagnostic constructed two scenes with the same robot/obstacles/pickup markers but different task order. Moving right caused reward +0.9 in one and -0.1 in the other. Another equal-observation pair differed only in dynamic lifetime: a block with lifetime 0 was removed before movement, whereas lifetime 2 persisted, producing a collision. Thus a memoryless `pi(a|o)` faces observation aliasing. The correct policy-facing formulation is a POMDP with observation map O(s), or a history-conditioned belief state `b_t(s)=P(s_t=s|o_0,a_0,...,o_t)`.

Recurrent memory or frame stacking can estimate some timers and task context, but cannot recover arbitrary never-observed task priority/order perfectly. An explicit active-goal channel and time budget are simpler initial fixes for a fully observable benchmark. A separate intentionally partially observable task can then test memory scientifically.

## 3.4 Exact transition order and dynamic-block semantics

`src/env/manufacturing_env.py:319-366` performs: validate action -> increment step -> remove expired blocks -> possibly spawn one block -> decrement lifetimes -> attempt robot movement -> subtract time -> process current task -> compute flags/observation/info.

The .02 parameter is **one Bernoulli trial per environment step**, not .02 independently for each grid cell, despite the configuration comment. Over a full 200-step episode there are four expected successful spawn trials before accounting for lack of free cells; this is not a claim of four simultaneously blocked cells. A new block is assigned lifetime 3-6 then immediately decremented. Entries that reach zero remain visible until removal at the start of the next update. There is no moving obstacle, velocity, behavioral intent or persistent obstacle identity.

Spawn excludes static obstacles, robot, existing blocks and pending pickups. It does **not** exclude dropoffs or all task positions, despite the comment. Dynamic occupancy changes before the selected action is executed, so a cell that appeared free when the policy chose an action may become blocked. Snapshot A* cannot guarantee avoidance of that event. Collisions include boundaries, static obstacles and temporary blocks, leave position unchanged, and do not terminate the episode. No failure label distinguishes the collision source. Unreachable static tasks may simply consume the horizon.

Only the current task can be picked/delivered. Pickup is `if`; delivery is `elif`, so one step processes at most one task-stage transition. A later task pickup coinciding with the just-completed dropoff can make the next target already reached; staying should process it, but `compute_action` crashes first. `info` carries step count, collision and remaining deliveries, not total reward or pickups. Calls after termination are not guarded; consumers are responsible for stopping.

## 3.5 Exact reward and incentives

\[
r_t=-0.1-5\mathbf1\{C_t\}+1\mathbf1\{P_t\}+10\mathbf1\{D_t\}.
\]

Here C means attempted invalid motion/collision, P active-task pickup, D active-task delivery. Verified event values are -5.1 for a boundary collision, +0.9 for pickup and +9.9 for delivery. For any rollout, undiscounted total is `-0.1*T - 5*C + pickups + 10*deliveries`; pickup and delivery counts must be tracked separately. The saved failed baseline episode has one delivery, two pickups, 200 steps and zero collisions: `-20+2+10=-8`, consistent with its CSV.

Selected exact source excerpt from `src/env/manufacturing_env.py:329-338`:

```python
new_pos, collision = self._move_robot(action)
if collision:
    # Collision penalty
    reward -= 5.0
else:
    self.robot_pos = new_pos

# Time penalty for each step
reward -= 0.1
```

Successful three-task, collision-free episodes have `33 - .1*T`; 43 steps gives 28.7, matching an existing row. This identity is a useful diagnostic, not a learned result.

| Objective | Incentive actually present |
| --- | --- |
| Pickup and delivery | Explicit +1/+10, but only active task |
| Efficiency and completion time | Negative cost per step plus discounting; no distance-to-goal shaping |
| Collision avoidance | Large -5 per event; soft tradeoff, no action constraint |
| Priority | Fixed sorted order; no priority-weighted reward or learned task choice |
| Recovery | No recovery bonus, failure-specific shaping or adaptation objective |
| Shortest paths | Indirect pressure when comparing otherwise equal successful trajectories; no explicit shortest-path target |

Waiting through 200 steps yields -20 with no progress. A successful path is better undiscounted, but under partial observation and unsuccessful exploration, waiting can be preferable to many costly collisions. This is a plausible incentive explanation, not proof of the training cause. Sparse goal signals, hidden active goals, zero entropy bonus and small training budget are competing explanations that require ablations.

Repeated pickup harvesting is prevented for a valid task by its monotone status. Overlapping endpoints still need tests. There is no explicit incentive to exploit early failure termination because collisions do not terminate. Success ends future time penalties, intentionally favoring completion. A collision can remain rational under a soft expected-return objective if its cost buys enough progress; no formal safety guarantee follows. Penalizing time alone does not account for energy, comfort, risk exposure, traffic law or emergency behavior.

## 3.6 Actual PPO architecture and preprocessing

`src/rl/train.py:85-92` selects SB3 `MlpPolicy`. The loaded checkpoint confirms a `FlattenExtractor`: `(10,10,4)` is flattened to 400 features, not processed by a CNN. The channels are binary float observations; SB3's image normalization condition does not divide this non-uint8 0-1 Box by 255. There is no VecNormalize, visual encoder, pretraining, recurrence or learned latent dynamics model.

The actor and critic have separate MLP branches: `400 -> 64 -> Tanh -> 64 -> Tanh`. Actor head is `64 -> 5` categorical logits; critic head is `64 -> 1`. Total trainable parameters: 60,038. Inference `deterministic=True` chooses the most likely discrete action. Training samples from the action distribution for exploration. Shared FlattenExtractor has no learned parameters; these actor/critic features should not be called a learned predictive state.

The checkpoint inspection provides direct evidence of this architecture and optimizer rather than relying solely on current library defaults: `evidence/checkpoint_loaded.json` and `evidence/checkpoint_archive.json`.

## 3.7 Hyperparameter ledger

| Setting | Value | Evidence/source of value |
| --- | --- | --- |
| Policy | MlpPolicy | Explicit training source; loaded ActorCriticPolicy |
| Requested total steps | 50,000 | `config.yaml:17`, checkpoint `_total_timesteps` |
| Actual saved steps | 57,344 | Loaded `num_timesteps`; no retraining in audit |
| Environments | 4 | Configuration and saved checkpoint |
| Rollout length per environment | 2,048 | Saved checkpoint; unspecified in constructor |
| Transitions per rollout | 8,192 | 4 x 2,048 |
| Epochs per rollout | 10 | Saved checkpoint |
| Batch size | 64 | Saved checkpoint; 128 batches per full epoch |
| Learning rate | .0003, constant | Source and loaded optimizer |
| gamma / GAE lambda | .99 / .95 | Config/source/checkpoint |
| Policy clip epsilon | .2 | Loaded clip schedule at progress 1 |
| Advantage normalization | True | Archive metadata |
| Entropy coefficient | 0 | Saved checkpoint; stochastic action sampling still exists |
| Value loss coefficient | .5 | Saved checkpoint |
| Value clipping | None | Saved checkpoint |
| Max gradient norm | .5 | Saved checkpoint |
| Target KL | None | Saved checkpoint; no target-KL stopping configured |
| Optimizer | Adam, betas (.9,.999), epsilon 1e-5, weight decay 0 | Loaded optimizer |
| Seed | None | Saved metadata; training code supplies none |
| Device | CPU in original artifact metadata | Loaded on CPU during diagnostics |
| Model saving | Final fixed filename | Training lines 101-104; no best-model selection |

`ceil(50000/8192)=7` full rollouts gives `7*8192=57344`. Ten epochs per rollout implies 70 PPO training epochs in `_n_updates`; this counter is not 70 environment episodes or necessarily 70 optimizer steps. There are 1,280 minibatches per rollout if all ten epochs run, but actual historical execution logs are unavailable.

The [versioned SB3 documentation](https://stable-baselines3.readthedocs.io/en/v2.3.2/modules/ppo.html) is a reference for the pinned implementation. The checkpoint was actually saved by SB3 2.8.0. Archive evidence takes precedence for historical settings; we do not equate the two runtime versions.

## 3.8 Policy gradients and the clipped objective

The policy-gradient idea is to increase the log probability of actions with above-baseline return:

\[
\nabla_\theta J\approx\mathbb{E}[\nabla_\theta\log\pi_\theta(a_t|o_t)\widehat A_t].
\]

The critic estimates `V_phi(o_t)`, the expected discounted return under the current policy. Advantage means how much better an action performed than that baseline; it is not an immediate reward or an exact causal effect. A baseline independent of the selected action reduces variance without changing the ideal expected policy gradient. Approximation, bootstrapping and finite data introduce practical error.

\[
r_t(\theta)=\frac{\pi_\theta(a_t|o_t)}{\pi_{\theta_{old}}(a_t|o_t)},
\quad
L^{CLIP}=\mathbb{E}_t\left[\min\{r_t\widehat A_t,
\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\widehat A_t\}\right].
\]

The ratio r here is an importance ratio, **not environment reward**. `theta_old` produced the rollout; `theta` is being optimized; the expectation is the empirical average of sampled rollout timesteps; epsilon is .2. For positive advantage, growing the selected action probability beyond 1.2 times its old value stops improving this surrogate. For negative advantage, making its ratio smaller than .8 stops improving the objective. The `min` chooses the pessimistic branch for either sign. For A=2 and ratio=1.4, unclipped contribution is 2.8 and clipped is 2.4, so 2.4 is used. For A=-2 and ratio=.6, values are -1.2 and -1.6, so -1.6 is used.

Clipping discourages some large changes, but it does not strictly enforce a KL bound or a safety constraint. Changes in other actions and repeated gradient steps can still move the policy substantially. PPO's clipped surrogate is described by [Schulman et al. (2017)](https://arxiv.org/abs/1707.06347); the mathematical examples here are derived explanations, not reported experiments.

SB3 minimizes approximately `-L_clip + .5*L_value - 0*entropy`. Value loss is the mean squared difference between return targets and critic predictions; gradients are clipped to norm .5. PPO reuses one on-policy rollout for ten minibatch epochs, then collects fresh data. It does not use a long-lived off-policy replay buffer.

## 3.9 TD learning, GAE and timeout handling

\[
\delta_t=r_t+\gamma(1-d_t)V(o_{t+1})-V(o_t),\qquad
\widehat A_t=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}.
\]

TD error compares immediate reward plus bootstrapped next value with current value. GAE combines multi-step TD residuals: lambda near zero favors lower-variance, more bootstrapped estimates; lambda near one approaches longer-return estimates with more variance. Critic target is `A_hat + V_old`. Formula masks must respect actual terminal boundaries and rollout ends; this simplified d is true terminal, with special treatment for time limits.

In inspected SB3 2.3.2 `collect_rollouts`, a timeout with `TimeLimit.truncated` and `terminal_observation` adds a critic bootstrap to the sampled reward before return calculation. DummyVecEnv auto-resets finished environments and returns the next initial observation while retaining terminal information in `info`. Mixing Gymnasium's five-value raw step API with SB3 VecEnv's four-value API would therefore be wrong. Callback logged raw episode rewards should remain separate from bootstrap-adjusted learning targets. See `evidence/sb3_rollout_source.txt`; the GAE method is grounded in [Schulman et al.](https://arxiv.org/abs/1506.02438).

## 3.10 Exploration, stability, efficiency and generalization

On-policy learning follows data from the current/just-collected behavior policy; off-policy methods can learn from other behavior distributions if their update is designed for it. PPO is model-free: it estimates policy/value, not next states. Model-based learning fits or uses a transition model to evaluate future actions. Training in a simulator does not turn PPO into model-based RL.

PPO is a defensible educational choice: a mature implementation, discrete-action support, actor/critic visibility and broadly stable updates. It was not shown to be the best choice. Hidden target information, fixed-size flattened maps, missing seed control, no entropy bonus and only 57k transitions are important confounders. Possible improvements require controlled tests: explicit goal representation, successful exploration/curriculum, task-aware features, meaningful diagnostic logging and perhaps imitation initialization. These are proposed, not performed.

Training stability is not the same as successful task learning. A stable waiting policy can have consistently poor returns. Sample efficiency should be measured against environment interactions and wall time, not inferred from algorithm reputation. Generalization requires held-out layouts/task rules/dynamics with multiple trained seeds; current resampling from the same generator is only in-distribution evaluation.

## 3.11 Alternative methods: conceptual, not implemented

| Method | Mechanism and fit | Limitation in this task |
| --- | --- | --- |
| DQN | Learns Q(o,a), discrete argmax actions, replay and target network; plausible sample-reuse baseline | Same observation aliasing and exploration difficulty; no guarantee of outperforming PPO |
| SAC | Off-policy stochastic actor with entropy objective; standard SB3 implementation for continuous actions | Present action space is discrete; discrete SAC would require a different implementation |
| TD3 | Deterministic continuous actor, twin critics, delayed updates | Designed for continuous controls, unsuitable as a direct drop-in for five discrete moves |
| A2C | On-policy actor-critic, simpler single-update-style rollout optimization | Potentially less reuse/stability; still no dynamics model or task disambiguation |
| MPC | Repeated finite-horizon prediction/optimization using a specified dynamics model | Needs dynamics/uncertainty/cost design; known grid physics can make analytic MPC strong |
| Model-based RL | Learned dynamics plus planning or policy learning in imagination | Model bias, coverage and compounding error can outweigh sample-efficiency gains |
| Imitation learning | Fit behavior from A* demonstrations; useful warm start | Copies expert limits, distribution shift from expert states, no inherent safety guarantee |
| A* | Searches known grid topology with explicit target; no training | Snapshot dynamics and privileged goal information make comparison asymmetric |

## 3.12 A* deep dive and the necessity question

`f(n)=g(n)+h(n)`: g is path length from start; h is Manhattan distance to goal. Cardinal moves have cost one, so Manhattan distance never overestimates a static-grid shortest path and is consistent. With correct search bookkeeping and nonnegative costs this supports shortest-path optimality for a reachable static target. Obstacles lengthen routes and do not invalidate the lower bound. The actual search was checked against BFS in 100 small randomized layouts.

For a grid with V=N^2 and E at most 4V, a heap-based search is commonly analyzed near `O((V+E) log V)` with `O(V)` bookkeeping, subject to duplicate entries and implementation details; this implementation does not discard stale heap entries explicitly. General tree-search A* can require exponential time/memory in path depth. Path `pop(0)` adds linear list-shift work per move. At N=10, these costs are small compared with training a policy.

A* optimizes one current target on a frozen occupancy snapshot. It does not optimize global task ordering, uncertain future occupancy or a time-expanded graph. Unreachable targets return `None`; both baseline interfaces wait, but only `run_episode` correctly handles an already-reached goal. Dynamic failures need replanning from actual state, not blindly consuming stale waypoints.

Why RL if A* solves it? For the present known, small grid, there is no demonstrated necessity or empirical advantage. A* is more interpretable, needs no training and succeeds much more often in observed samples. PPO can offer fast fixed-cost inference after training, but search on 100 cells is already cheap. Research justification must introduce a problem A* does not directly model: hidden state, stochastic motion, interactive agents, unknown dynamics or long-horizon risk tradeoffs, and compare against stronger classical alternatives including temporal planning. Merely adding random blocked cells does not establish an RL advantage. Both approaches need explicit safety mechanisms for anything beyond a toy benchmark.
