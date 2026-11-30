# Phase 2 preregistered protocol v1

Frozen before any PPO training. SHA-256 of the exact machine-readable
`protocol_v1.json`: **0f53198170519155515789e5478af8ba2b0eb18aa554188afdd875816d3e5f91**. Frozen UTC: 2026-11-29T17:35:40.679314+00:00.
Phase 1 base: `7647441848da0ba4bcccc0dc65cf8e5001e1b3d3`. The JSON is authoritative for all
seeds, hashes, thresholds, hyperparameters and stopping rules. No learned result
was available when this document was written.

## Questions and hypotheses

Can PPO learn goal-directed navigation with observable task state within a bounded
CPU pilot, then transfer to a pickup/delivery task? Does it exceed trivial behavior
without a fallback? Reproduced observation aliasing is a correctness defect; its
causal contribution to the historical optimization failure remains unisolated.
Hypotheses and primary/secondary metrics are enumerated in the JSON.

## Scenarios and curriculum

Five stages: 4x4 navigation while initially carrying; 4x4 pickup/delivery; 6x6 static
wall/gap layouts; temporary blockages; three sequential tasks. Engineering success
thresholds remain 98%, 95%, 90%, 85%, 80%. A* reaches 100% on all five validation
banks, so no threshold reduction is justified by baseline infeasibility.

Each stage has 16 debugging, 100 validation, 24 final-ID and 24 shift definitions:
820 new serialized scenarios. Only debugging/validation may execute. Final banks
are defined/hash-checked only. The accepted original 64-scene bank is preserved.
Training procedurally samples a separate 100,000-seed namespace per stage; training
streams are seeded 101,202,303, vector ranks add0..3. Stage1 training/validation use
disjoint ordered start-goal pairs. Stage2 splits complete robot/pickup/dropoff triples
by hash. Stages3-5 separate horizontal/vertical layout families; this is a stronger
generalization challenge, not a claim of universal IID sampling. Empty Stage1/2 maps
necessarily overlap in topology; pair/triple separation does not eliminate all
compositional overlap. No per-role repeated content fingerprint is allowed.

## Information and reward

Accepted v2 Dict observations, equal public full information for all methods.
Stages1/2 have no obstacle schedules. Full dynamic stages expose future births;
no predictive-learning claim or privileged oracle comparison is made. Stage1's
explicit initial carrying state removes pickup discovery for a navigation sanity
check. H=40 for both early stages preserves identical network input shape; effective
Stage1 budget24 is observed. Reward v1 (-.1,-5,+1,+10) is the sole trained variant.
Potential Manhattan shaping is implemented/tested as a future experiment, not trained.

## Architecture, optimizer and terminal boundaries

SB3 2.3.2 MultiInputPolicy, flatten each Dict tensor; separate [64,64] tanh actor and
critic; orthogonal default initialization and Adam. Early-stage feature dimension305,
47,878 parameters; default Phase1 10x10 configuration has218,118. Input dimension
changes with the declared curriculum, not through a new neural architecture.
Four serial vector environments, n_steps128, batch64, ten epochs, LR.0003, gamma.99,
GAE.95, clip.2, entropy coefficient0, value coefficient.5, gradient norm.5, targetKL.03.
Short rollouts permit more updates within the pilot; targetKL bounds excessive updates.
Entropy0 retains the historical setting rather than mixing an exploration treatment.
Network/gradient/preprocessing diagnostics run before learning with no optimizer step.

The budget is part of the finite mission. Raw evaluation reports truncation; the
training adapter makes that boundary absorbing to prevent value bootstrap into a
nonexistent continuation. Optional shaping uses gammaPhi(next)-Phi(current), Phi=0
at both task success and finite timeout. It uses only public Manhattan mission
coordinates, no privileged shortest path. This terminal convention is explicit.

## Budgets, selection and progression

Stage1: 24,576 actual collected transitions per seed, three seeds, maximum73,728.
Stage2: at most40,960 additional per seed, only if **all three** Stage1 policies meet
98/100 validation success. Stage2 transfers same-seed selected weights/optimizer;
parent interactions remain included in the global budget. Maximum total196,608,
below the authorized200,000. Collection blocks512, validation every4096 after
updates and at initialization. Every segment uses a constant LR/clip. Actual counters
and conservative crash reservations are recorded in a cross-run ledger. No Stage3-5
PPO training is authorized by this protocol. No replacement runs or hidden extensions.

Select on validation success, completion, fewer collisions, fewer steps, then earliest
checkpoint. Initialization is excluded. Preserve all checkpoints and representative
first-two success/failure trajectories. No final test is executed. Per-policy Wilson
intervals are descriptive across scenarios; repeated selection and three seeds do not
support confirmatory superiority claims or a precise population training-seed interval.

## Stopping, failures and acceptance

Immediate numerical failure stops; resource caps600 seconds/run,1800 campaign seconds,
2GB peak process working set. After8192 steps, two consecutive zero-success windows
with >=98% stay or >=80% collision actions trigger early stop. Exact timestep cap
always stops. Meaningful learning gateD requires every seed >=80% success and at
least20 percentage points over random's46%; engineering gateE remains98% all seeds.
If Stage1 fails, stop progression and report diagnostics. Any seed reaching66% without
all meeting98% yields partial pilot acceptance; no seed reaching66% yields rejection.
Engineering pass supports **pilot learning sanity only**, never full curriculum.
All negative results and deviations are retained. Protocol changes require explicit
versioned deviations, never silent threshold/difficulty edits.

## Reproduction and sources

Python3.10.11, Windows CPU, Torch2.3.1+cpu, deterministic algorithms, one Torch thread;
no package upgrade/cloudGPU. The explicit training command needs this JSON, its exact
digest and the authorization token, plus committed reviewed source. Every checkpoint
records code commit, source/config/lock/model hashes, schema, curriculum, generator,
seed, actual interactions, parent, hardware, timing and selection criteria.
See [SB3 PPO documentation](https://stable-baselines3.readthedocs.io/en/v2.3.2/modules/ppo.html) for the implementation
contract, and [Ng, Harada and Russell](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)
for the potential-difference shaping construction under its MDP assumptions.
