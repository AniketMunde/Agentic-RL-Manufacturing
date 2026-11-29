# 9. BMW PhD interview preparation

## 9.1 Thirty-second explanation

"I built a simulated factory navigation project combining a custom Gymnasium environment, a PPO policy, an A* baseline and modular planning/execution wrappers, with API and dashboard interfaces. The evaluation exposed an important limitation: the saved PPO policy fails to complete tasks and A* performs better. The language plan is also not yet connected to the environment's sampled tasks. I would present it as a foundation in sequential decision-making and failure analysis. My next research step would be an action-conditioned dynamics model evaluated in closed-loop planning before moving to driving simulation."

Approximately 90 words; rehearse for natural timing. Do not call the proposed predictive model completed work.

## 9.2 Two-minute explanation

"The motivating problem is a robot collecting objects and delivering them through a factory while avoiding obstacles and responding to temporary blocked zones. I represented it as a grid with five movement actions and automatic pickup and delivery. I integrated Stable-Baselines3 PPO for learned navigation and A* as a classical baseline, then added Planner, Executor, Evaluator and Recovery wrappers and demonstration interfaces.

The important technical lesson is that integration does not by itself establish intelligent behavior. My parser produces structured task descriptions, but the executor currently resets the environment to independently sampled tasks, so language does not yet ground the robot's mission. The software agents are sequential modules, not multi-agent reinforcement learning. Recovery retries a newly reset scene rather than diagnosing and repairing the same failed task.

The PPO model is a feedforward actor-critic MLP over four grid channels. Those channels hide the active pickup and obstacle lifetimes, so the policy faces partial observability. Existing results show zero PPO successes in twenty episodes against nineteen for A*. A separate seeded diagnostic also found policy stalling and repeated collisions. The comparison needs stronger controls because A* has privileged task information and the original evaluation is unpaired.

This connects to autonomous driving through closed-loop decision-making, prediction uncertainty and rigorous evaluation, rather than vehicle realism. The current code has no learned world model. I propose learning action-conditioned future state and occupancy, comparing it with analytic dynamics, then testing whether predictive planning improves recovery under controlled uncertainty. A negative result against A* would still be useful if it explains the model's limitations clearly."

Approximately 260 words; adjust speaking pace instead of omitting limitations.

## 9.3 Five-minute technical explanation

"The project investigates a simplified manufacturing task: move a robot to an active pickup, then to its delivery location, while avoiding static obstacles and temporary blocks. I chose a grid so I could inspect state transitions and compare a learned policy with an interpretable planner. The current configured problem is ten by ten, fifteen static obstacles, three prioritized tasks and a two-hundred-step limit. Actions are four cardinal moves plus staying. Pickup and delivery are automatic on arrival, so this is navigation and task-stage simulation rather than manipulation.

The environment returns a ten-by-ten-by-four float tensor. It marks obstacles, all pending pickups, the current delivery target while carrying and the robot. A full simulator state also contains ordered task records, their priorities and statuses, the active task index, temporary-block timers and step count. That difference matters: two states can have the same observation but different active tasks or block lifetimes and therefore different outcomes for the same action. I can demonstrate this with constructed equal-observation pairs. I would describe the policy-facing problem as partially observable, although the complete simulator state can define an MDP.

The PPO integration uses Stable-Baselines3 MlpPolicy. The checkpoint flattens four hundred features into separate actor and critic branches, each with two sixty-four-unit tanh layers. The actor outputs five categorical logits and the critic a scalar value. Four DummyVecEnv environments collect rollouts in one process. The configured learning rate is three times ten to the minus four, gamma .99 and GAE lambda .95. Saved defaults include 2,048 steps per environment, minibatches of 64, ten epochs and clip range .2. The fifty-thousand-step request produced 57,344 saved steps because PPO completes full rollouts.

PPO optimizes a clipped probability-ratio objective weighted by estimated advantage. The critic and GAE reduce variance, while clipping discourages some excessive policy updates; it does not impose a formal trust-region or safety guarantee. This model learns an action distribution and expected return, not the next-state transition distribution. The simulator's Python update rules are programmed dynamics, not a learned world model.

Reward is exactly minus .1 per step, minus five per collision attempt, plus one for pickup and plus ten for delivery. It penalizes time but does not explicitly reward shortest distance, task priority or recovery. With sparse discovery and hidden goals, a collision-averse policy can stall. That is a plausible explanation, but I would test observation, exploration and reward factors separately rather than claim one proven cause.

The baseline uses Manhattan-heuristic A* on a snapshot of occupancy, navigating to the environment's privileged active target. It is appropriate for the known deterministic geometry. I found two different baseline execution loops: offline evaluation handles empty paths and clears blocked routes, while incremental execution has an already-at-target crash and stale-cache behavior. These inconsistencies must be repaired before claiming an algorithm comparison.

The orchestration layer parses a command, executes, aggregates metrics and optionally retries. The task list is currently ignored by execution, and retry resets the world. The Streamlit dashboard has a separate loop with different dynamics/horizon defaults and no recovery. I would not describe it as a fully language-grounded or adaptive multi-agent system.

Evidence is mixed in an instructive way. Six smoke tests pass, but focused diagnostics reproduce important defects. Original artifacts show PPO zero-of-twenty success and A* nineteen-of-twenty. A new twenty-scene paired-initial-state diagnostic also found zero PPO successes, while A* completed all scenes. The saved checkpoint uses newer dependencies than requirements, causing loading to fail in the pinned environment. These findings make reproducibility and failure analysis the strongest current engineering contribution.

For a World Action Model PhD, I see this as a foundation, not direct prior completion of the role's research. My next study would collect mixed-policy transitions, use a compact encoder and action-conditioned probabilistic transition model, and compare a receding-horizon planner against repaired A*, PPO and an oracle with true dynamics. I would evaluate prediction horizons, calibration, closed-loop success, collisions, recovery and decision latency on held-out scenarios. I would distinguish that forward model from a joint world/action generator and from a VLA policy. Once the protocol is reliable, I would move to a laptop-scale driving environment with heading, velocity, lane rules and kinematic bicycle dynamics, preserving uncertainty and safety limitations explicitly."

Approximately 700 words; intended for a five-minute explanation with pauses. Use a diagram and invite follow-ups if the interviewer wants depth on one component.

## 9.4 Role alignment matrix

Assessment is based on the supplied role title, not an independently inspected BMW job advertisement or internal architecture. Interview relevance is a reasoned inference.

| Area | Existing repository evidence | Gap / improvement | Likely relevance |
| --- | --- | --- | --- |
| RL knowledge | SB3 PPO integration, reward/action/observation definitions | Derive PPO/GAE and explain failure; library use alone does not prove mastery | High foundation |
| Sequential decisions | Multi-stage pickup/delivery, horizon | Explicit task/history representation and causal action effects | High |
| State-action modeling | Programmed discrete transitions | Learned, probabilistic, history-aware dynamics absent | Central gap |
| Simulation engineering | Custom Gymnasium environment | Validation, realistic dynamics, sensor/traffic models absent | High |
| Experimental design | Baseline and CSV metrics | Paired scenarios, multiple training seeds, holdouts and uncertainty | Central improvement |
| Policy evaluation | Deterministic checkpoint inference | Trajectories, OOD and latency, fair information access | High |
| Classical planning | A* search and task-stage control | Dynamic time-aware planning, continuous feasibility | High |
| Dynamic environments | Random block birth/expiry | No moving/interactive agents, velocities or intent | Useful concept, limited fidelity |
| Failure analysis | Reproducible software/policy defects identified in audit | Same-scene failure diagnosis and recovery experiment | High research skill if understood |
| Predictive modeling | No learned transition model | Dataset, model, losses, open-/closed-loop tests | Central gap |
| World-model knowledge | No original implementation evidence | Explain latent dynamics, joint WAM distinction and model exploitation | Central conceptual preparation |
| Automotive domain | No driving source or results | Bicycle dynamics, maps, interaction, sensor uncertainty | High new learning |
| Safety-critical systems | Collision penalty only | Constraints, monitoring, ODD, safety lifecycle and evidence limits | High |

Overall: a **useful foundational project with indirect relevance**, insufficient on its own as evidence of prior World Action Model or autonomous-driving research. It can support a credible interview if you understand its implementation and limits deeply, own the negative results and propose a disciplined extension. It should not be marketed as production robotics, a learned simulator or validated driving technology.

## 9.5 Credible contribution language

Say: "I integrated PPO and A* in a custom navigation simulator and investigated why the learned baseline failed." Say: "The software separates planning, execution and evaluation, but task grounding and failure-aware recovery remain incomplete." Say: "I propose an action-conditioned model and a controlled comparison; it is not yet implemented."

Avoid claiming an RL performance improvement, adaptive task replanning, multi-agent RL, end-to-end language control, world-model development or automotive safety assurance. If asked about AI coding assistance, report your actual process honestly. Git history cannot establish which files were generated or manually authored. Explain concrete checks you personally understand; this audit's newly generated reports/diagnostics were produced with coding-agent assistance, but that does not establish historical authorship of the application.

## 9.6 Preparation exercises

Trace one pickup/delivery by hand and compute reward. Construct two indistinguishable observations with different active tasks. Derive one PPO clipped update for positive and negative advantage. Explain why a time-limit bootstrap differs from success termination. Draw the actual API and dashboard paths without connecting nonexistent calls. Design a fair same-scene A*/PPO comparison, then explain why matching seeds alone is insufficient for exogenous events. Finally, define a small falsifiable world-model hypothesis and describe what a negative result would teach.
