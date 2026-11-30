# Historical PPO failure analysis

This document was written before Phase 2 learning. Historical evidence remains
under the original `reports/evidence/` and `artifacts/historical_v1/` contracts.
The v1 checkpoint is never deserialized into v2.

| Factor | Established evidence | Causal limit / Phase 2 response |
| --- | --- | --- |
| Observation aliasing | Identical old tensors can have different active goals and transition rewards | Defect proven; contribution to the trained policy's failure is not isolated |
| Missing active goal | Old four channels show task endpoints without the active pointer | v2 exposes the active navigation target to all controllers |
| Hidden task state | Old inputs omit carrying/order/active task state | v2 task rows and context eliminate those specific ambiguities |
| Reward incentives | Waiting 200 actions returns -20; 200 collision attempts return -1020 before task events | Waiting beats unsuccessful collision-heavy exploration, but efficient completion has better reward |
| Sparse success | Historical policy delivered zero tasks in saved and later diagnostic evaluations | Training discovery frequency was not completely logged; sparse training trajectories remain a hypothesis |
| Exploration | Later diagnostic: 3,588/4,000 stay actions (89.7%),408 left,4 right; no up/down | This is inference behavior, not an observed training-action history |
| Episode horizon | Historical horizon200, three tasks | Feasible for A*, but does not establish adequate exploration budget for PPO |
| Network | Flattened400 inputs, separate64x64 tanh actor/critic,60,038 parameters | Capacity/inductive-bias contribution unknown; no architecture ablation yet |
| PPO settings | LR.0003,gamma.99,GAE.95,n_steps2048,batch64,epochs10,entropy0,clip.2 | Zero entropy bonus may permit collapse; it does not remove stochastic training sampling |
| Training budget | Actual57,344 transitions for nominal50,000, four environments | SB3 collects complete rollouts; insufficient budget is plausible, not demonstrated |
| Monitoring | Original callback observed environment zero only; seed absent | Historical learning dynamics cannot be reconstructed from the incomplete reward curve |
| Runtime | Checkpoint saved with Python3.13/NumPy2/SB3 2.8; pinned3.10 stack fails to load it | Keep its runtime separately documented; do not change historical evidence |

Original saved results show PPO0/20 successes; subsequent diagnostic also0/20 with
zero delivery completion. The old comparison had information-access and scene
pairing limitations. Phase 2 differs in observations, initialization, task difficulty,
rollout length, terminal adapter and monitoring. Consequently, even successful v2
learning would not establish that observation correction alone caused improvement.
No single-factor causal claim will be inferred from this compound rehabilitation.

The initial pilot keeps reward v1, the64x64 branch architecture, learning rate,
gamma, GAE and entropy coefficient. It changes n_steps to128 for frequent small-budget
updates and sets targetKL.03 as an update safeguard. These are declared conditions,
not a matched historical ablation. Later controlled experiments must isolate goal
ablation, entropy, shaping, horizon and data budget one factor at a time.
