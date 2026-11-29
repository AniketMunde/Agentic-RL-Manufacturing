# 10. Technical interview questions and model answers

Seventy-five questions, grouped into fifteen themes. **Repository** states what the inspected implementation demonstrates. **Concept** states the technical explanation or a proposed improvement; it does not claim you already implemented it. Use these answers as study material, not as a substitute for being able to derive and demonstrate the mechanisms. Code anchors and executed evidence are detailed in reports 01-04; verified research references are in report 06.

## 10.1 Project architecture

### Q01. What problem does your project actually solve?

**Repository:** It simulates one point robot completing fixed-order pickup/dropoff tasks on a randomized grid. A* usually succeeds in the inspected samples, while the saved PPO controller does not. **Concept:** The abstraction studies navigation and sequential task stages, not manipulation, perception or physical manufacturing. Its engineering value is exposing a complete simulator/controller/evaluation loop that can be inspected. I would describe successful classical navigation and an unsuccessful learned baseline separately, rather than imply the full hybrid system solves arbitrary manufacturing instructions.

### Q02. Does the user's instruction determine the robot's destination?

**Repository:** No. The regex parser returns string-valued task dictionaries, but `ExecutorAgent.run` ignores them and resets randomly sampled coordinate tasks. Two distinct commands produced identical seeded episodes. **Concept:** A grounded system needs a station registry, validated task IDs/coordinates, a plan-to-environment interface and tests that changing a destination changes execution. Parsing text correctly is only one layer; grounding and verifying the resulting goal are separate contracts.

### Q03. Does Streamlit call the backend orchestration pipeline?

**Repository:** No. It calls its own `run_live_episode`, creates a new environment, predicts actions and accumulates metrics directly. It uses .03 dynamic probability and a UI horizon, unlike configuration .02/200. **Concept:** A shared rollout runner would make API, CLI and UI behavior comparable. Rendering can subscribe to recorded step events while controller choice, task binding, recovery and termination remain centralized. Shared imports alone do not establish shared execution semantics.

### Q04. Which modules are independently reusable?

**Repository:** A* accepts explicit grid/search inputs and metric aggregation accepts episode dictionaries; these are the least coupled utilities. RuleBasedAgent reads private environment state; the checkpoint requires `(10,10,4)` observations. **Concept:** Reuse should follow contracts, not class names. Define typed observations, actions, scenarios and results; keep controllers separate from simulator internals. A driving migration can retain evaluation structure but must redesign geometry, controls, state representation and policy parameters.

### Q05. What is the main architectural defect?

**Repository:** The plan-to-task boundary is missing, and several rollout implementations disagree on controller edge cases and recovery. A returned plan can look executable without affecting behavior. **Concept:** I would first make task/scenario injection explicit and test end-to-end semantics, then consolidate one rollout engine. Adding more agents or an LLM would not fix a broken contract. The priority is observable correctness, traceable controller identity and same-task failure handling.

## 10.2 Python and software engineering

### Q06. Why are mutable globals risky in FastAPI?

**Repository:** One global environment/executor is shared; requests temporarily change `use_rl`, and restoration lacks `try/finally`. Concurrent synchronous requests can interleave. **Concept:** Request-scoped state or isolated simulation jobs avoid cross-request task/controller corruption. A lock can serialize a prototype but limits throughput. Use `try/finally` for restoration and return effective per-run metadata. This is a source-level risk; the audit did not perform concurrent load testing or observe an actual race.

### Q07. Are optional dependencies really optional here?

**Repository:** Optional import guards exist, but importing the baseline through `src.rl` eagerly imports train/evaluate and therefore SB3. The API can also swallow checkpoint-load errors. **Concept:** A dependency is optional only if the complete import/execution path works without it. Lazy imports, narrow exception handling and explicit availability status make that true. A fallback should reveal why it occurred, rather than silently changing the algorithm under the same apparent request.

### Q08. What makes a model artifact reproducible?

**Repository:** A ZIP and pinned requirements exist, but their versions disagree; the old stack cannot deserialize the checkpoint. No original seed manifest is saved. **Concept:** Persist code commit, interpreter and transitive package versions, config/data/split hashes, seed roles, hardware, training logs and checkpoint hash. Reproducibility includes loading and inference, not just having weights. Exact GPU determinism may remain limited, so report numerical tolerance and statistical reproducibility separately.

### Q09. How would you improve error handling?

**Repository:** Model loading can silently return None; planner network exceptions escape its JSON fallback; invalid generation parameters can hang; zero retries cause an unbound variable. **Concept:** Validate at boundaries, catch expected exceptions narrowly and preserve typed failure reasons. Return no-path, incompatible-model and exhausted-budget statuses explicitly. Unexpected programming errors should be logged and surfaced. Error handling must preserve evidence and avoid silently reporting a different controller as successful requested behavior.

### Q10. What tests matter more than adding many smoke tests?

**Repository:** Six tests assert mostly types and keys; they miss task grounding, empty paths, controller labels and numerical metrics. **Concept:** Write tests around meaningful contracts: known state/action reward, identical scenario replay, plan-induced task changes, unreachable/already-at-goal distinction, all vector slots, restoration after exceptions and source-independent BFS comparison. Use small deterministic fixtures that fail on real defects. A test that merely re-creates a dictionary in the implementation adds little confidence.

## 10.3 Gymnasium and simulation

### Q11. What is the Gymnasium reset/step API?

**Repository:** Raw reset returns `(obs,info)` and step returns `(obs,reward,terminated,truncated,info)`; current consumers unpack these correctly. **Concept:** Terminated means the task's terminal condition, truncated means an external cutoff such as a time limit. SB3 VecEnv has a different interface and auto-reset behavior. Treating a raw reset tuple as an observation or bootstrapping from the next episode's initial state creates errors. Preserve terminal observations and boundary flags when collecting transition data.

### Q12. Is your environment an MDP or a POMDP?

**Repository:** Complete simulator state can define an MDP, but policy observations hide active pickup identity, order, timers and time budget. Equal-observation counterexamples produce different rewards/transitions. **Concept:** It is a POMDP from the policy's view. Recurrence can summarize available history but cannot reconstruct arbitrary never-observed priority perfectly. First establish a full-observation benchmark with an explicit active goal; then introduce intentional partial observability as a controlled research factor.

### Q13. Is the environment deterministic when seeded?

**Repository:** Seeding controls a private Python RNG; initial scenes and identical action histories can be replayed. Random dynamic births still define stochastic transitions in the task formulation. **Concept:** A seeded implementation is a reproducible sample of a stochastic process, not a fully predictable policy input. With diverging actions, robot-dependent birth candidate sets can produce different events from matching RNG draws. Exact counterfactual replay needs saved state and explicit exogenous event semantics.

### Q14. What does a dynamic obstacle mean in your simulator?

**Repository:** It is a blocked coordinate with an integer lifetime, sampled by one global per-step Bernoulli trial. It does not move or choose actions. **Concept:** A traffic participant needs velocity, heading, shape, intention and response to ego behavior. Temporary occupancy is a useful minimal uncertainty experiment but a weak interaction model. Calling these blocks moving vehicles would exaggerate fidelity and obscure the prediction variables a driving world model actually needs.

### Q15. Why does state accounting matter?

**Repository:** Environment tracks steps/task index; runners track rewards/collisions/deliveries. Caller caps and recovery attempts are not unified into one termination/cost record. **Concept:** Metrics depend on a consistent episode definition. Separate pickup and delivery events, true terminal versus timeout, caller cancellation, exception and retry budget. Preserve task/scenario identity across recovery. Otherwise an easier reset scene or omitted failed attempts can inflate success and make reward/path comparisons misleading.

## 10.4 Reinforcement learning fundamentals

### Q16. What exactly does the PPO model learn?

**Repository:** A categorical policy `pi(a|o)` and scalar expected-return critic `V(o)` through actor/critic MLPs. **Concept:** The actor chooses behavior; the critic supplies a baseline and bootstrapped learning targets. These weights can implicitly reflect environment regularities without providing an explicit next-state predictor. Learning high return is different from learning a calibrated physical model. No transition loss or next-observation head exists in this repository.

### Q17. Why PPO instead of DQN?

**Repository:** PPO is selected directly in training; no DQN comparison or recorded algorithm-selection study exists. **Concept:** PPO is convenient for stable actor-critic experimentation and discrete actions, whereas DQN is a plausible replay-based value-learning alternative with potentially better sample reuse. Neither fixes ambiguous observations or sparse discovery automatically. I can justify PPO as an integration choice, but cannot claim it was empirically optimal. A fair comparison would share representation, scenarios and tuning budget.

### Q18. What is exploration versus exploitation here?

**Repository:** PPO samples categorical actions during learning and uses deterministic prediction in evaluation. Its saved entropy coefficient is zero. **Concept:** Exploration gathers information or reaches new states; exploitation selects behavior currently estimated to yield high return. Zero entropy bonus does not eliminate sampling, but can permit early collapse toward waiting. Curriculum, demonstrations or intrinsic signals are proposed remedies to test, with separate controls so improved performance is not wrongly attributed to PPO alone.

### Q19. How do on-policy and off-policy learning differ?

**Repository:** PPO collects recent rollouts, optimizes them for ten epochs and then collects new data; it has no persistent replay dataset for arbitrary old behavior. **Concept:** On-policy objectives rely on the collecting policy or controlled corrections around it. Off-policy algorithms are designed to reuse other behavior distributions, such as DQN/SAC replay. PPO's importance ratio supports its local surrogate, not unrestricted reuse of stale expert/random datasets. A dynamics model can instead be trained supervised on mixed-policy transitions.

### Q20. What does discounting change?

**Repository:** Gamma is .99 in training, not part of environment reward computation. **Concept:** Discounting weights earlier rewards more strongly and limits distant return contribution; `1/(1-gamma)` is a rough effective scale, not a strict planning horizon. It can favor quick pickup over distant delivery under uncertainty. The exact episodic undiscounted metrics remain separate. Compare algorithms with the same external objectives and disclose gamma rather than treating reward and discounted value as interchangeable.

## 10.5 PPO mathematics

### Q21. Explain the PPO probability ratio and clipping.

**Repository:** Epsilon=.2 and the stored behavior-policy rollout provides old action log probabilities. **Concept:** The ratio `pi_new(a|o)/pi_old(a|o)` measures how an update changes the probability of a sampled action. The clipped surrogate takes a pessimistic minimum with advantage-weighted clipping. Positive advantage stops gaining beyond ratio 1.2; negative advantage stops gaining from ratios below .8. It discourages selected excessive updates, but does not impose a strict KL bound or guarantee improvement/safety.

### Q22. Why have an actor and a critic?

**Repository:** Separate two-layer 64-unit branches output action logits and a scalar value. **Concept:** The actor defines the policy; the critic estimates expected return to reduce variance and support bootstrapping. A state-value baseline does not need to predict the physical next state. Critic error can bias bootstrapped advantages and destabilize updates. Inspect value loss/explained variance alongside task success rather than assuming actor-critic architecture implies successful learning.

### Q23. Derive the role of GAE.

**Repository:** Gamma=.99 and lambda=.95. **Concept:** Form TD residual `delta=r+gamma*V(next)-V(current)` with correct boundary handling, then sum residuals with powers of `gamma*lambda`. This blends shorter bootstrapped estimates with longer return estimates. Smaller lambda typically reduces variance while increasing dependence on critic accuracy; larger lambda uses longer noisy outcomes. Advantages are learning estimates, not exact causal action values. SB3 also normalizes them within its update procedure.

### Q24. Why can saved steps exceed requested timesteps?

**Repository:** Four environments times 2,048 rollout steps gives 8,192 transitions per collection. Seven full collections give 57,344, exceeding the requested 50,000. **Concept:** Many on-policy implementations finish the collection/update unit rather than stopping halfway through the target. Distinguish environment transitions, vector steps, episodes, epochs and optimizer minibatches. Mislabeling these counters makes sample-efficiency claims unreliable. This explanation is confirmed by metadata, without rerunning training.

### Q25. How are time limits handled in value learning?

**Repository:** Success sets terminated; reaching the horizon without success sets truncated. Inspected SB3 code bootstraps timeouts using the terminal observation. **Concept:** A true terminal often has no continuation value, while a time limit can cut off an otherwise continuing process. Bootstrapping must match the objective and state representation, particularly if the finite deadline itself defines the task. Never bootstrap using an auto-reset next-episode observation. Explicit remaining time helps represent a genuine finite-horizon task consistently.

## 10.6 Reward engineering

### Q26. State the exact reward function.

**Repository:** `-.1 -5*collision +1*pickup +10*delivery`, with task interactions restricted to the active task. Priority and recovery have no separate reward. **Concept:** For T steps, C collision attempts, P pickups and D deliveries, total is `-.1*T-5*C+P+10*D`. This identity validates logs and reveals which outcomes are missing. A full successful three-task collision-free run has return `33-.1*T`. Do not describe an unimplemented distance or recovery bonus.

### Q27. Does it reward the shortest path?

**Repository:** There is a time penalty and discounting, but no distance shaping or optimal-path target. **Concept:** Among equal successful outcomes without collisions, fewer steps improve return, so there is indirect efficiency pressure. Under uncertainty or differing completion/collision outcomes, maximizing return need not minimize geometric distance. Compare path efficiency using an appropriate reference and report waits, failures and safety tradeoffs. A* directly minimizes snapshot path length; PPO optimizes expected discounted reward.

### Q28. Why might the policy learn to wait?

**Repository:** Waiting for 200 steps costs -20; collision attempts cost an additional -5 each. Native inference chose stay 89.7% of the time, with some repeated-collision episodes. **Concept:** Sparse success, hidden active targets, limited data and zero entropy bonus can make cautious stagnation locally attractive during optimization. This is a set of plausible mechanisms, not a proven causal diagnosis. Vary one factor at a time and inspect visitation, action entropy and success-event frequency.

### Q29. Is a collision penalty a safety constraint?

**Repository:** No action filter or formal constraint exists; collisions leave position unchanged and continue the episode. **Concept:** A penalty trades risk against other return terms and can permit harmful behavior when compensated. A hard constraint or safety monitor explicitly limits allowed actions under stated assumptions, though imperfect models/sensing can still fail. In driving, risk severity, exposure, rules and fallback capability require separate evidence. No scalar reward alone establishes safety compliance.

### Q30. How would you improve the reward scientifically?

**Repository:** Current event reward is simple and inspectable; no redesign was performed. **Concept:** First repair observability and evaluation so reward changes are interpretable. Test potential-based shaping `gamma*Phi(next)-Phi(current)` with carefully matched assumptions if dense progress is needed; arbitrary distance bonuses can alter optimal behavior or create loops. Keep an unchanged external success/safety metric, audit event totals, and compare against reward-free classical planning. More reward terms are not automatically a better task definition.

## 10.7 A* and classical planning

### Q31. Explain A*'s heuristic and optimality conditions.

**Repository:** Unit-cost cardinal moves with Manhattan heuristic, merged static/dynamic blocked cells and a heap. **Concept:** Manhattan distance is admissible and consistent on this static graph, supporting shortest-path search under standard bookkeeping/nonnegative-cost conditions. Dynamic changes invalidate a frozen path's future feasibility; they do not make the static heuristic wrong. A* correctness must be distinguished from execution correctness. The audit found zero distance mismatches against BFS on 100 small static scenes.

### Q32. Why use RL if A* already solves this problem?

**Repository:** Current results establish no learned-policy advantage; A* is the stronger observed controller. **Concept:** RL needs a justified target such as unknown stochastic dynamics, partial observation, interactive traffic or long-horizon competing objectives. Even then, compare against temporal planning, belief-aware control or other strong classical methods. Learning is not necessary merely because a simulator is dynamic. A rigorous project can conclude that known-grid search is sufficient and study where that conclusion breaks.

### Q33. What happens for an empty or unreachable path?

**Repository:** A* returns `[]` when start equals goal and `None` when no route exists. `run_episode` handles both with stay; `compute_action` handles only None and crashes on `pop(0)` for empty. **Concept:** These are different contracts: already-at-target should trigger interaction/completion processing, while unreachable needs wait/replan/failure status. Testing only the offline episode loop misses an API/dashboard execution defect. Consolidate controller behavior instead of maintaining duplicated fixes.

### Q34. How should dynamic replanning work?

**Repository:** Offline baseline clears paths after collisions or a known next-cell block; incremental Executor behavior can retain stale waypoints. **Concept:** Revalidate paths against current observations, replan from actual position after rejected moves and include time if known block expiry matters. A newly appearing block between action selection and movement remains uncertain. Replanning is reactive; anticipating occupancy requires a temporal model. Neither mechanism can guarantee collision freedom without explicit assumptions about update order and observability.

### Q35. How do A* and PPO computational costs differ?

**Repository:** A* searches at most a small 100-cell graph; PPO uses a 60,038-parameter network after costly training. No latency benchmark exists. **Concept:** PPO amortizes decision computation into training, while A* searches online. On tiny maps, search can already be inexpensive, so network inference is not an automatic advantage. Report end-to-end latency distributions, sample collection and training compute. Compare equal information and task difficulty rather than generic claims that learning is faster or more general.

## 10.8 Agent orchestration

### Q36. Are the four software agents independent learning agents?

**Repository:** No. They are modules with fixed invocation/branching, mostly deterministic rules and no shared learning objective or independent policies. PPO is the single learned controller. **Concept:** Software-agent naming, classical autonomy, hierarchical control, LLM tool use and multi-agent RL are different categories. MARL would involve multiple interacting learning policies and an appropriate joint environment/reward formulation. The present orchestration can be useful modular design without claiming that stronger category.

### Q37. Is the planner LLM-powered?

**Repository:** Optional LangChain code exists, but default configuration disables it; API passes no key/model settings and dashboard explicitly disables it. The audit did not call an LLM. **Concept:** A fixed LLM-to-JSON parser is still not autonomous tool selection or a language-conditioned motor policy. Validate schema, station grounding and failure handling if enabled. Deterministic parsing may be sufficient for a small station vocabulary and offers lower cost and easier reproducibility.

### Q38. Does recovery genuinely adapt after failure?

**Repository:** It receives only the original command, invokes the same planner and resets/retries execution; no failure trace is used. **Concept:** Adaptive recovery should preserve the failed mission, diagnose blockage/collision/timeout and select an appropriate response, such as route repair, waiting or a different controller. Measure recovery on the same problem with all attempt costs. A successful new random scene is evidence of retry, not causal evidence that a failure was resolved.

### Q39. What does EvaluatorAgent observe?

**Repository:** Only completed episode dictionaries, reduced through `compute_metrics`; it does not observe live trajectories or interrupt unsafe actions. **Concept:** A post-hoc evaluator summarizes behavior, whereas a runtime safety monitor influences behavior. Both are useful but serve different roles. For driving, preserve detailed events and exposure-normalized metrics and add an independently specified intervention layer. Calling a statistics wrapper a safety evaluator would overstate implemented capability.

### Q40. How would you make the system more agentic without an LLM?

**Repository:** Current decisions are fixed controller selection and success-based retry. **Concept:** Add explicit goals, stateful execution context, failure diagnosis, a small controller-selection policy and auditable decision records. Rule-based transitions among navigate, wait, replan and abort can be autonomous and testable. Use an LLM only for a real language-understanding need, with a validated boundary. More autonomy should mean observable goal-directed adaptation, not additional class names or unnecessary probabilistic parsing.

## 10.9 Experimental methodology

### Q41. Were the original PPO/A* results fairly paired?

**Repository:** No. Evaluation runs PPO then A* on successive unseeded resets. A* also has privileged active-task access absent from PPO observations. **Concept:** Share serialized initial scenes, observation/goal information, budgets and metrics; use common exogenous-event rules. Keep a privileged oracle as a separately labeled baseline. Identical environment class and average episode count do not guarantee identical difficulty or information. A comparison can be informative without supporting a causal algorithm-superiority claim.

### Q42. Are identical seeds sufficient for fairness?

**Repository:** Constructor seeds reproduced all 20 initial scenes in the new diagnostic, but dynamic spawn candidates depend on robot/task state. **Concept:** Matching seeds controls initial random draws, not necessarily policy-dependent event streams. Use indexed exogenous event schedules or cloned RNG/state with documented semantics, and permit identical interactive agents to react to different ego actions. Compare initial-state pairing and realized-dynamics comparability separately. A seed is a reproducibility tool, not a complete experimental design.

### Q43. How should confidence intervals be computed?

**Repository:** Existing outputs contain means only and one trained policy. **Concept:** Use paired scenario differences and multiple trained seeds; account for both seed and scenario clustering. A hierarchical bootstrap or appropriate mixed analysis avoids pretending repeated rollouts from one policy are independent training runs. Wilson intervals summarize a simple binomial rate under assumptions, but do not measure all generalization uncertainty. Report raw values, effect sizes and intervals, with significance tests secondary to practical relevance.

### Q44. What does zero observed collision mean?

**Repository:** Original PPO rows have no collisions but also no deliveries; new scenes reveal repeated collisions. **Concept:** Zero events in a finite sample is not zero risk, and a policy that never moves can appear safe while being useless. Report progress jointly with risk and exposure. Under independent trials the rough rule-of-three upper event probability is 3/n at 95%, but scenario dependence and distribution shift limit that interpretation. Toy event rates do not estimate road safety.

### Q45. How do you separate training and test scenarios?

**Repository:** No explicit split exists; resets resample one generator without recorded seeds. **Concept:** Group trajectories by complete layout/scenario before splitting, keep adjacent windows and counterfactual branches together, and reserve unseen topology/dynamics ranges. Tune on validation, freeze test manifests and record dataset hashes. A new random seed can still sample familiar layouts and does not by itself establish OOD generalization. Report exact shift dimensions and whether they were used for method selection.

## 10.10 World Models

### Q46. What is the difference between a policy and a world model?

**Repository:** PPO maps an observation to action probabilities; no transition predictor exists. **Concept:** A policy answers 'what should I do?', while an action-conditioned world model answers 'what may happen if I do this?'. A critic predicts return, not necessarily the next world state. A planner can use a world model to derive actions, or a policy can learn within imagined rollouts. These components can coexist but require distinct objectives and validation.

### Q47. Does PPO understand environmental dynamics?

**Repository:** Its weights may encode correlations useful for reward, but no next-state output or predictive accuracy test exists, and observed control is unsuccessful. **Concept:** Avoid anthropomorphic claims. A model-free policy can exploit learned regularities without reconstructing causal dynamics. Conversely, a good forward predictor may not choose useful actions. Define 'understand' operationally through counterfactual prediction, calibration and control tests, rather than infer it from a neural network or simulator interaction.

### Q48. How would you predict future observations conditioned on actions?

**Repository:** This is proposed, not implemented. **Concept:** Collect aligned `(o,a,r,o_next,flags)` transitions; encode the observation/history, combine the latent with action embedding, predict next latent/state and decode task-relevant outputs. Use probabilistic heads for stochastic occupancy and history for hidden state. Validate action sensitivity with alternate actions from matched states. Compare against persistence, action-agnostic prediction and analytic motion so the model cannot succeed merely by copying static cells.

### Q49. How would you evaluate multi-step accuracy and avoid compounding errors?

**Repository:** There are no predictive rollouts. **Concept:** Roll the model forward under fixed recorded or intervention action sequences, compare with true futures at increasing horizons and mask episode boundaries. Separate teacher-forced from free-running results and report relevant events, not only pixels. Short MPC horizons, multi-step losses and additional real data can help but need ablations. Replanning limits accumulated execution error; it does not prove the imagined future is correct or remove systematic optimism.

### Q50. Why not learn everything in pixels?

**Repository:** Observations are symbolic binary grids, not camera images. **Concept:** State/occupancy models are cheaper, interpretable and better matched to the first decision-making question. Photorealistic prediction can spend capacity on textures unrelated to control, while a compact latent can still miss safety details. Choose representation by task and evaluate its sufficiency. Camera world models become appropriate when studying perception-conditioned prediction, but require much more data, geometry and compute than this initial laptop experiment.

## 10.11 World Action Models and VLA

### Q51. What does World Action Model mean?

**Repository:** No WAM is implemented. **Concept:** Terminology varies: a forward model predicts futures conditioned on supplied actions; a joint WAM, such as the cited DreamZero formulation, generates coupled future states/video and actions. Define the conditional distribution explicitly. A forward MLP plus an optimizer is legitimately model-based planning, but not automatically the same architecture as a joint video/action foundation model. Clarify the intended meaning in the interview before comparing methods.

### Q52. How is a WAM different from a VLA?

**Repository:** Neither exists; the parser and PPO are separate and not grounded together. **Concept:** A VLA typically predicts actions from visual/language context; a joint WAM includes future-world prediction as part of modeling/generation. Hybrids can share latents and objectives, so the distinction concerns trained inputs, outputs and losses rather than a mutually exclusive label. Neither a natural-language interface nor a grid tensor alone establishes a VLA. Refer to RT-2 and DreamZero with their actual evaluation domains.

### Q53. What is action-future consistency?

**Repository:** No generated action/future pairs are available. **Concept:** A jointly generated future must be realizable by the accompanying actions in the actual environment. Plausible video alone is insufficient. Execute generated controls from matched initial conditions and compare predicted and realized states/events, accounting for stochasticity. Test multiple candidate actions and policy-induced distribution shift. This links generative modeling to closed-loop evaluation and is a more meaningful control criterion than appearance fidelity alone.

### Q54. What literature would you connect to this project?

**Repository:** There is no paper implementation or citation-supported new algorithm. **Concept:** World Models/Dreamer clarify latent dynamics and imagination; MILE/Think2Drive connect prediction to simulated driving; GAIA-2 illustrates controlled future generation; DreamZero anchors joint WAM terminology; DriveWorld-VLA links latent prediction and multimodal planning. Report 06 gives verified titles/authors/years/links. Explain mechanisms and limitations rather than imply their reported gains transfer to a tiny grid or were reproduced here.

### Q55. What is a defensible laptop-scale WAM-related contribution?

**Repository:** It would be an extension. **Concept:** Study when action-conditioned compact dynamics improve recovery under controlled uncertainty, with equal-information PPO, strong temporal classical planning and true-dynamics references. Add an action/world consistency experiment if later learning actions jointly. Novelty should be a clear hypothesis, method or evaluation insight, not just applying a large model name. A small reproducible study with calibrated uncertainty and honest negative results can be more informative than an infeasible foundation-model training plan.

## 10.12 Autonomous driving

### Q56. Where do perception, prediction and planning differ?

**Repository:** The grid supplies exact symbolic occupancy and goals; no sensor perception exists. **Concept:** Perception estimates current scene entities; prediction forecasts possible future actor/world evolution; planning chooses ego behavior/trajectory under objectives and constraints. Their uncertainty and interfaces interact. A model can integrate them, but evaluation still needs to distinguish errors. Calling the environment's occupancy array perception would hide sensing, localization, tracking and calibration problems central to real driving.

### Q57. How would you extend to continuous vehicle dynamics?

**Repository:** Current robot makes instantaneous unit moves and has no heading/speed. **Concept:** Introduce `(x,y,heading,speed)` and acceleration/steering actions in a kinematic bicycle model with wheelbase, fixed dt, footprint and bounds. Turning radius depends on steering; control sequences create trajectories rather than grid jumps. Validate integration and collision geometry, then add actuator delay/steering-rate limits. The low-speed model omits tire slip and high-speed stability, so explicitly restrict its operating assumptions.

### Q58. Which simulator would you start with?

**Repository:** No driving simulator is integrated. **Concept:** Start with the repaired grid or a small state-based HighwayEnv task; its Windows support is best effort and must be smoke-tested. CommonRoad supports reproducible motion-planning scenarios, SUMO traffic interaction and MetaDrive procedural driving. Current CARLA is substantially heavier and should follow a justified sensor-fidelity need. This recommendation is based on official documentation, not a measured benchmark or guaranteed installation on this laptop.

### Q59. How do modular and end-to-end driving architectures compare?

**Repository:** It uses modular software wrappers but is not a full driving stack. **Concept:** Modular pipelines have explicit interfaces and localized debugging; learned end-to-end systems optimize larger sensor-to-trajectory/action mappings and can retain auxiliary heads/maps/safety control. End-to-end does not imply the absence of structured representations. Both require closed-loop robustness and safety evidence. Public research architectures illustrate possibilities; this audit does not establish BMW's proprietary production design.

### Q60. How would you handle unseen traffic situations?

**Repository:** Random blocks do not represent traffic interaction or OOD detection. **Concept:** Define an operational domain, evaluate held-out actor behaviors/layouts/weather as appropriate, model multiple futures and detect uncertainty or representation novelty. Use conservative runtime constraints and a tested minimum-risk response when confidence is insufficient. Avoid claiming uncertainty solves unknown unknowns. Report failure and intervention rates, domain coverage and latency; unseen interactive situations may invalidate both learned predictions and classical assumptions.

## 10.13 Safety and uncertainty

### Q61. How would you represent uncertainty?

**Repository:** Current policy outputs action probabilities, but these are not calibrated collision probabilities or a dynamics uncertainty model. **Concept:** Use probabilistic transition/event heads for outcome variability and ensembles or Bayesian approximations for some model uncertainty. Test likelihood, Brier score, reliability and selective prediction under shift. Separate uncertainty about the world from stochastic policy choice. A narrow ensemble can agree confidently on a shared error, so disagreement is evidence to evaluate, not a safety certificate.

### Q62. How would you evaluate safety in closed-loop simulation?

**Repository:** Only collision attempts and completion are logged. **Concept:** Use scenarios with right-of-way, following, crossing and occlusion; measure collisions/near misses, rule violations, minimum distance, TTC where appropriate, acceleration/jerk, intervention and minimum-risk behavior. Normalize by exposure and report progress alongside conservatism. Use independent monitors and targeted stress tests, with explicit simulator/actor limitations. Successful scenarios cannot establish real-road safety or standards compliance.

### Q63. Explain ISO 26262 and SOTIF conceptually.

**Repository:** No safety lifecycle or compliance artifacts exist. **Concept:** ISO 26262 addresses functional safety and malfunction-related hazards of vehicle E/E systems through a development lifecycle. ISO 21448 addresses unreasonable risks from intended-functionality insufficiencies, including relevant sensing/performance limits and foreseeable misuse. These are complementary concerns, not interchangeable collision metrics. A research prototype can borrow hazard/assumption/validation discipline, but citing standards or passing simulation tests does not demonstrate compliance.

### Q64. Can a chance constraint guarantee no collision?

**Repository:** No probabilistic safety constraints exist. **Concept:** A constraint such as predicted collision probability below alpha depends on calibration, model completeness and correct aggregation across time/actors. It bounds a modeled risk, not necessarily true-world risk. Distribution shift, hidden hazards and actuator limits can invalidate assumptions. Known geometric constraints, runtime monitoring, conservative fallback and explicit residual-risk reporting complement probability estimates. Zero predicted risk is especially suspect outside data coverage.

### Q65. What is the difference between comfort and safety?

**Repository:** Neither physical comfort nor vehicle stability is modeled. **Concept:** A non-colliding trajectory can still have harsh braking, excessive jerk or steering changes; comfortable smooth motion can still violate right-of-way or follow too closely. Evaluate acceleration, jerk, steering/rate limits and legal/safety constraints separately. In emergencies some comfort cost is acceptable to reduce hazard. A single weighted reward can obscure these tradeoffs, so expose component metrics and priority rules.

## 10.14 Research design

### Q66. What would constitute a meaningful PhD contribution?

**Repository:** Current integration is educational engineering, with no established predictive-model novelty. **Concept:** A contribution could be a new action/world consistency method, uncertainty-aware planning approach, controlled evaluation protocol or well-supported finding about failure/generalization. It needs a precise gap, falsifiable hypotheses, strong baselines and evidence beyond one simulator/seed. Merely adding a Transformer, calling wrappers agents or improving a dashboard is insufficient research novelty. Scope the claim to what the experiments can actually establish.

### Q67. How do you distinguish action correlation from causal effects?

**Repository:** The simulator allows controlled actions, but original evaluations do not record counterfactual branches. **Concept:** Clone full state and exogenous conditions, intervene with alternate actions and compare outcomes. Logged expert actions can be confounded by hidden hazards, so a conditional predictor is not automatically causal. Include diverse action coverage and identify unobserved variables; for interactive traffic, allow other agents' responses under the same rules. Explain where the simulator supports interventions and where realism assumptions remain.

### Q68. What if the learned model performs worse than A*?

**Repository:** PPO already performs worse in inspected samples; a learned model has not been tested. **Concept:** Report the result and separate prediction error, planner error, information access and computational budget. Compare with true dynamics under the same search to isolate model bias. Check whether deterministic known navigation leaves little benefit for learning. A negative result can motivate a more meaningful uncertainty/interaction question, but do not manipulate reward/difficulty or omit strong baselines to manufacture an advantage.

### Q69. Which ablations would you prioritize?

**Repository:** None exist. **Concept:** First explicit goal versus old observation, then analytic versus learned ego dynamics, action-conditioned versus action-agnostic prediction, memory versus one frame and uncertainty-aware versus expected-return planning. Hold dataset, seed bank, planner budget and external metrics fixed. Measure model/planner quality separately. Later vary horizon and data collection mixture. Prioritize ablations that distinguish plausible mechanisms rather than many cosmetic network variants with no research question.

### Q70. How would you make recovery a scientific experiment?

**Repository:** Recovery currently resets the scene, so its success is not same-task repair. **Concept:** Inject a controlled disturbance into a fixed reachable task, preserve scene/mission identity and compare recovery policies under identical post-failure budgets. Record detection latency, decision time, interventions, success, collisions and total cost. Include wait/replan/classical fallbacks and an oracle. A method that abandons hard tasks or silently resamples cannot claim an improved recovery rate.

## 10.15 Critical analysis and personal ownership

### Q71. What is your most important negative result?

**Repository:** Saved PPO completes none of 20 episodes, and a new seeded diagnostic also gives zero success with predominant staying and some repeated collisions. **Concept:** This shows that integrating a mature algorithm is not evidence of a solved task. I would explain the hidden-goal problem, exploration/reward hypotheses and evaluation limitations, then propose tests that isolate causes. I should not generalize from one failed checkpoint to all PPO or assert a single cause without intervention.

### Q72. What parts were generated using coding agents?

**Repository:** Four coarse commits do not establish historical authorship or generation provenance. This audit's reports/diagnostic scripts were generated with coding-agent assistance. **Concept:** Answer from your actual development records, identifying generated scaffolding, reviewed changes and independently understood decisions. Do not invent a personal authorship narrative. Responsible ownership means being able to trace behavior, reproduce defects, justify changes and explain validation limits regardless of the original authoring tool.

### Q73. How did you validate and correct AI-generated code?

**Repository:** Existing tests pass but missed important defects; this audit reproduced those defects without editing application code. No corrections were implemented here. **Concept:** Describe only validation you actually performed: reading execution paths, testing meaningful contracts, comparing A* with an independent reference and checking artifact/runtime compatibility. Future corrections need targeted regression checks and integration validation. Do not claim that a coding agent's confident explanation, a passing smoke suite or this proposed fix list proves corrected behavior.

### Q74. What are the limitations of grid-based simulation?

**Repository:** Point geometry, five moves, exact binary occupancy and memoryless temporary blocks omit physical vehicle/traffic behavior. **Concept:** Missing continuous dynamics, sensing errors, finite footprints, latency, actor interaction and legal/comfort constraints restrict transfer. A grid remains useful for isolating task observability, model error and planning tradeoffs cheaply. Its value is controlled abstraction, provided conclusions stay within it. Demonstrating success here would still not prove a driving system works.

### Q75. What would you do first with one week or one month?

**Repository:** Defects and evidence are now documented; no application changes or retraining were authorized. **Concept:** In one week, understand/reproduce key traces, correct your spoken claims and prepare an evidence-based presentation. After change approval, fix task grounding, observation and controller/evaluation contracts. In a month, add a small transition dataset/model and fixed-budget MPC comparison with strong baselines. Prioritize scientific validity and uncertainty analysis before a new UI, large language model or photorealistic simulator.
