# 6. World Models and World Action Models

## 6.1 What a world model is

A world model predicts how a task-relevant environment evolves. A map describes where things are; a policy chooses what to do; a dynamics model predicts what happens next. In learning research, a learned world model is fitted from experience and often uses a compact hidden representation rather than reconstructing every physical detail. A useful prediction must preserve information needed for downstream decisions, not simply produce visually plausible frames.

Suppose the robot faces a narrow passage. A policy can choose 'right' directly. A world model can estimate the consequences of 'right now', 'wait then right', or 'detour', allowing a planner to compare those possibilities. A good model can also generate imagined training trajectories or flag disagreement between predicted and actual outcomes. These are possible uses, not capabilities of the present repository.

The simplest deterministic latent formulation is:

\[
z_t=E_\phi(o_t),\qquad \widehat z_{t+1}=F_\theta(z_t,a_t).
\]

Here o is an observation, E an encoder, z a task-relevant latent state, a an action, and F an action-conditioned transition predictor. Optional heads decode future occupancy, robot position, reward or terminal probability. Repeatedly apply F under `a_t,...,a_{t+H-1}` to obtain an imagined future. A latent that loses active goals or velocity cannot become sufficient merely by calling it a state.

In a POMDP, `z_t=E(o_t)` may be inadequate. Instead infer `z_t` from observation/action history, for example `h_t=GRU(h_{t-1},E(o_t),a_{t-1})`, or maintain a belief distribution. The programmed simulator may know task order and obstacle lifetime, but an observation-only learner cannot recover information never revealed in its history.

## 6.2 Probabilistic action-conditioned prediction

\[
p_\theta(z_{t+1}\mid z_t,a_t),\qquad
p_\theta(z_{t+1:t+H}\mid z_t,a_{t:t+H-1})
=\prod_{k=0}^{H-1}p_\theta(z_{t+k+1}\mid z_{t+k},a_{t+k}).
\]

The product expression assumes the chosen latent is Markov sufficient. Recurrent/belief models condition on their state/history instead. Stochasticity is needed when several futures are valid. Averaging 'pedestrian waits' and 'pedestrian crosses' into one smooth mean trajectory may predict a physically implausible middle outcome. Mixtures, discrete latent variables, ensembles and trajectory sampling offer different ways to represent alternatives.

**Aleatoric uncertainty** reflects irreducible variability relative to the available information, such as random future block births. **Epistemic uncertainty** reflects limited data/model knowledge, such as an unseen layout. An ensemble's spread can approximate some epistemic uncertainty but is not an automatically calibrated probability of failure. Proper scoring rules, reliability checks and shifted-distribution evaluation are needed.

Long-horizon errors compound because a model is evaluated on its own predicted inputs rather than true states. In a stylized Lipschitz setting with one-step error epsilon and amplification L, error can scale like `epsilon * sum_{i=0}^{H-1} L^i`; stochastic dependence, state aliasing and distribution shift complicate this bound. More one-step accuracy alone does not guarantee good long-horizon control. Short receding horizons, multi-step training, real-data aggregation, residual corrections and uncertainty penalties are hypotheses to test.

## 6.3 Action conditioning and counterfactual meaning

A model that predicts future video without actions can learn correlations in common behavior but cannot necessarily answer 'what if the ego brakes instead?' Action conditioning explicitly supplies candidate actions. It allows controlled comparisons only if actions are synchronized with transitions, their meaning is stable and the dataset covers their consequences.

Statistical `p(next|state,action)` from logged driving does not automatically equal an interventional `p(next|state,do(action))`. Expert braking correlates with hazards; unobserved hazards can confound the association. In this simulator, we can clone complete states and random-generator/event state, then intervene with different actions to test action sensitivity under controlled conditions. For real interaction, other agents may respond to ego behavior, so fixed recorded trajectories are an approximation to causal closed-loop response.

A fixed random seed alone is not a complete counterfactual protocol here: action-dependent candidate-cell sets can consume the same draws differently. Serialize initial world state and use indexed exogenous events, or explicitly define response-conditioned dynamics. Do not infer causal validity from a visually plausible rollout.

## 6.4 What 'World Action Model' means

The label is not standardized across all research groups. Two formulations must be separated:

1. **Action-conditioned world model:** `p(future_world | history, candidate_actions)`. A planner supplies actions; the model scores or predicts consequences. This is the appropriate precise name for the proposed first extension in report 07.
2. **Joint world/action model:** `p(future_world, future_actions | history, task)`. The model generates states and actions together, potentially acting as a policy or using generated futures to guide action generation. DreamZero explicitly uses the WAM name for joint video/action modeling. This stronger formulation is not implied by adding a forward MLP to PPO.

A joint distribution can be factorized as `p(actions|history,task) * p(future_world|actions,history,task)` or as `p(future_world|history,task) * p(actions|future_world,history,task)`. Factorizations and training procedures affect action realization and consistency; a beautiful future does not guarantee its co-generated action can cause it. Evaluation must compare actual executed outcomes with predicted ones.

For the BMW interview, clarify which formulation the researchers mean: latent transition prediction for planning, joint action/future generation, or a broader predictive-control model. The supplied role title alone does not establish a proprietary BMW architecture or exact model family. Use precise distributions and evaluation tasks instead of relying on the label.

## 6.5 Policy, simulator, world model, WAM and VLA compared

| Object | Inputs -> outputs | Learned predictive dynamics required? | Repository status |
| --- | --- | --- | --- |
| Programmed simulator | Full state and action -> next state/reward | No, rules are written in Python | Present and verified |
| PPO actor | Observation -> categorical action distribution | No | Present; unsuccessful checkpoint in observed scenes |
| PPO critic | Observation -> expected return | No, value is not next-state prediction | Present |
| Learned encoder | Observation/history -> features/latent | No; objective determines usefulness | Actor/critic MLP features exist, no predictive encoder objective |
| Learned world model | State/history + action -> future-state distribution | Yes | Absent |
| Joint WAM | History/task -> coupled future states and actions | Yes in the cited formulation | Absent |
| VLA | Vision + language/context -> actions | Not necessarily | Absent; regex/optional LLM plus separate grid policy is not VLA |
| A* | Graph, start and goal -> path | No | Present |

The distinction is supported by the training code constructing only `PPO('MlpPolicy',...)`, the loaded policy's actor/critic tensor shapes, and the absence of transition datasets, encoder/dynamics losses or future-state prediction heads. Source: `src/rl/train.py:85-99`, `src/env/manufacturing_env.py:298-366`, `evidence/checkpoint_loaded.json`.

**Explicit answer: the current repository does not contain a learned world model.** It learns `pi(a|o)` and `V(o)`, not `p(s_next|s,a)` or action-conditioned future observations. Although weights may implicitly reflect useful regularities in reward/dynamics, no callable predictive transition model or evidence of accurate forward prediction exists. PPO is model-free; training it inside a hand-coded simulator does not change that classification.

To legitimately become world-model-based, add a documented transition dataset, appropriate observation/history representation, trained action-conditioned dynamics and prediction heads, held-out prediction tests and a planner or learning procedure that actually uses predicted futures. Merely storing transitions or adding an unused encoder is insufficient. Joint WAM claims additionally require a joint action/world modeling objective and validation of realized action-future consistency.

## 6.6 Predictive planning and learned simulation

With a model, a planner can optimize candidate sequences:

\[
a_{t:t+H-1}^*=\arg\max_{a_{t:t+H-1}}
\mathbb{E}_{p_\theta}\left[\sum_{k=0}^{H-1}\gamma^k\widehat r_{t+k}
+\gamma^H V_f(z_{t+H})\right]
-\beta\,\mathrm{Risk}(a_{t:t+H-1}).
\]

Use known geometric constraints separately when possible. Model Predictive Control executes only the first action, observes reality, then solves again. Latent-space planning avoids decoding every pixel, but the latent still needs collision- and task-relevant information. Learned simulation can support policy updates in imagination rather than explicit search, as in Dreamer-style methods; a world model alone does not prescribe which planner to use.

In driving, sensor-level generation is useful for scenario/data synthesis, while state/occupancy-level prediction is often more economical for planning experiments. Neither visual realism nor one-step accuracy alone proves closed-loop benefit. Both open-loop prediction and feedback behavior must be evaluated, with exposure to unseen actions and interaction conditions.

## 6.7 Verified research reading list

This is a selective foundation and contemporary sample, not an exhaustive literature survey or claim that all listed approaches have independently verified performance. Titles/authors/years/links were checked against primary paper records on 29 November 2026. Contributions below summarize the papers' reported methods, not reproduced experiments. Full author rosters for long collaborations are available in the linked official records; lead-author citations are explicitly marked 'et al.' where abbreviated.

### R1. World Models

David Ha and Jürgen Schmidhuber, **2018**, [arXiv:1803.10122](https://arxiv.org/abs/1803.10122). Contribution: compact visual encoding, recurrent probabilistic dynamics and a controller illustrate learning/control through a model. Driving relevance: simulated car-control example, not road deployment. Project relevance: a foundational way to separate representation, transition prediction and control; none of those predictive components is present in this PPO wrapper.

### R2. Mastering Diverse Domains through World Models

Danijar Hafner, Jurgis Pasukonis, Jimmy Ba and Timothy Lillicrap, **2023 preprint**, revised 2024, [arXiv:2301.04104](https://arxiv.org/abs/2301.04104). Contribution: DreamerV3 learns dynamics and improves behavior through imagined trajectories with cross-domain stabilization. Driving relevance: model-based RL mechanism, not a driving-specific validation in this paper. Project relevance: demonstrates why a learned simulator plus policy learning is categorically different from PPO trained only in the real simulator. Do not confuse this exact preprint title with later differently titled publication records.

### R3. Model-Based Imitation Learning for Urban Driving

Anthony Hu, Gianluca Corrado, Nicolas Griffiths, Zak Murez, Corina Gurau, Hudson Yeo, Alex Kendall, Roberto Cipolla and Jamie Shotton, **2022**, NeurIPS, [arXiv:2210.07729](https://arxiv.org/abs/2210.07729). Contribution: MILE jointly learns latent scene dynamics and driving behavior from demonstrations with geometric structure. Driving relevance: simulated urban driving and imagined trajectories. Project relevance: motivates an A*-demonstration dataset and structured state prediction, while its camera/geometry machinery goes well beyond the grid.

### R4. GAIA-2: A Controllable Multi-View Generative World Model for Autonomous Driving

Lloyd Russell, Anthony Hu, Lorenzo Bertoni, George Fedoseev, Jamie Shotton, Elahe Arani and Gianluca Corrado, **2025**, [arXiv:2503.20523](https://arxiv.org/abs/2503.20523). Contribution: controllable multi-view driving generation with action/context conditioning. Driving relevance: future sensor-scene synthesis. Project relevance: clarifies conditioning and scenario generation, rather than providing evidence that a large video generator is needed for small-grid planning. The official [technical report](https://wayve.ai/wp-content/uploads/2025/03/GAIA_2_Technical_Report.pdf) describes its latent modeling setup.

### R5. World Action Models are Zero-shot Policies

Seonghyeon Ye, Yunhao Ge, Kaiyuan Zheng, Shenyuan Gao, Sihyun Yu, George Kurian, Suneel Indupuru, You Liang Tan, Chuning Zhu, Jiannan Xiang, Ayaan Malik, Kyungmin Lee, William Liang, Nadun Ranawaka, Jiasheng Gu, Yinzhen Xu, Guanzhi Wang, Fengyuan Hu, Avnish Narayan, Johan Bjorck, Jing Wang, Gwanghyun Kim, Dantong Niu, Ruijie Zheng, Yuqi Xie, Jimmy Wu, Qi Wang, Ryan Julian, Danfei Xu, Yilun Du, Yevgen Chebotar, Scott Reed, Jan Kautz, Yuke Zhu, Linxi "Jim" Fan and Joel Jang, **2026**, [arXiv:2602.15922](https://arxiv.org/abs/2602.15922). Contribution: DreamZero jointly models future video and robot actions using a pretrained video diffusion backbone. Driving relevance: conceptual predictive-action coupling; experiments concern robotics, not BMW roadworthiness. Project relevance: anchors the joint WAM definition and prevents relabeling a forward MLP as a completed comparable system. Its scale is outside the proposed laptop baseline.

### R6. DriveWorld-VLA: Unified Latent-Space World Modeling with Vision-Language-Action for Autonomous Driving

Feiyang Jia, Lin Liu, Ziying Song, Caiyan Jia, Hangjun Ye, Xiaoshuai Hao and Long Chen, **2026**, [arXiv:2602.06521](https://arxiv.org/abs/2602.06521). Contribution: connects latent future modeling to VLA planning through shared representations. Driving relevance: action-conditioned latent imagination for driving. Project relevance: a modern conceptual comparator for connecting prediction to control without decoding every frame. The repository has neither a VLA nor this shared predictive representation. Preprint claims are not reproduced here.

### R7. Think2Drive: Efficient Reinforcement Learning by Thinking in Latent World Model for Quasi-Realistic Autonomous Driving (in CARLA-v2)

Qifeng Li, Xiaosong Jia, Shaobo Wang and Junchi Yan, **2024**, ECCV, [arXiv:2402.16720](https://arxiv.org/abs/2402.16720). Contribution: learned latent dynamics support RL planning/control in simulated driving. Project relevance: a direct motivating link from model-free baseline to model-based driving experimentation, with a substantially stronger compute/scenario setting. 'CARLA-v2' in the title refers to the paper's benchmark terminology, not a current CARLA software version 2.0.

### R8. RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control

Anthony Brohan et al. (**54 authors**, full roster in the official record), **2023**, [arXiv:2307.15818](https://arxiv.org/abs/2307.15818). Contribution: incorporates robot action tokens into vision-language training. Driving relevance: conceptual multimodal policy conditioning, not an autonomous-driving deployment result. Project relevance: makes the VLA distinction precise; a regex parser alongside a separately trained MLP is not an end-to-end VLA.

### R9. Planning-oriented Autonomous Driving

Yihan Hu, Jiazhi Yang, Li Chen, Keyu Li, Chonghao Sima, Xizhou Zhu, Siqi Chai, Senyao Du, Tianwei Lin, Wenhai Wang, Lewei Lu, Xiaosong Jia, Qiang Liu, Jifeng Dai, Yu Qiao and Hongyang Li, **2023 CVPR**, 2022 preprint, [arXiv:2212.10156](https://arxiv.org/abs/2212.10156). Contribution: UniAD organizes connected driving tasks around planning. Project relevance: informs interface and objective design, while illustrating how far a full driving research pipeline extends beyond the present grid/controller.

### R10. Proximal Policy Optimization Algorithms

John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford and Oleg Klimov, **2017**, [arXiv:1707.06347](https://arxiv.org/abs/1707.06347). Contribution: clipped policy optimization for repeated minibatch updates. Driving/project relevance: controller-training foundation; it is not a learned environment model and provides no driving safety guarantee. Report 03 derives the objective with the repository's values.

### R11. High-Dimensional Continuous Control Using Generalized Advantage Estimation

John Schulman, Philipp Moritz, Sergey Levine, Michael Jordan and Pieter Abbeel, **2015 preprint / 2016 ICLR**, [arXiv:1506.02438](https://arxiv.org/abs/1506.02438). Contribution: exponentially weighted TD-residual advantage estimation. Project relevance: explains configured lambda=.95 and actor-critic variance/bias tradeoffs. The paper's continuous-control tasks do not imply continuous actions in this repository.

## 6.8 Reading strategy for the interview

First derive the policy/transition distinction and describe the observed POMDP. Then read R1/R2 for latent dynamics and imagination, R3/R7 for driving-oriented predictive control, and R5/R6 for contemporary action/world coupling. Use R8 to define VLA precisely. For each paper, ask: what is observed, what is generated, how actions condition futures, how uncertainty is represented, and whether evaluation is open-loop, closed-loop or both. Discuss measured evidence and failure modes rather than quoting unverified leaderboard claims.
