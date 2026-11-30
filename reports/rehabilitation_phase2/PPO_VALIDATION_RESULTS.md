# PPO validation results

| Training seed | Selected at | Validation success | Completion | Collisions/episode | Steps all | Timeout | Stay | Path efficiency (success only) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 16384 | 100.0% | 100.0% | 0.000 | 2.780 | 0.0% | 0.0% | 1.000 |
| 202 | 12288 | 100.0% | 100.0% | 0.000 | 2.780 | 0.0% | 0.0% | 1.000 |
| 303 | 16384 | 90.0% | 90.0% | 0.000 | 4.790 | 10.0% | 0.0% | 1.000 |

All selected PPO episodes report requested/effective controller=ppo, checkpoint hash
and fallback=false. Each policy evaluated the same100 validation scenarios as the
baselines. Checkpoint reload reproduced every task/action/cost outcome for all100
episodes of each seed; timing fields naturally vary. Debugging success after fixed
selection:101=16/16,202=16/16,303=14/16. Debugging did not select checkpoints.

Across three independent training seeds: mean selected validation success
96.7%, sample standard deviation
5.77 percentage points, range90-100%. These policies
reuse the same100 scenarios;290/300 is not300 independent scenarios. Per-policy
Wilson95% scenario intervals are96.30-100% for each100/100 policy and82.56-94.48%
for90/100. They are descriptive conditional-on-policy intervals, optimistic after
repeated checkpoint selection; no reliable population training-seed interval or
statistical superiority claim follows from three seeds.

Paired Stage1 baselines:random46%,stay0%,greedy100%,A*100%. Selected PPO differences
from random are+54,+54,+44 percentage points. Two seeds match the shortest-path
baseline on this bank; the third loses ten missions. Successful-only average length
for seed303 is computed on an easier successful subset and must not be called more
efficient than an all-success controller. Static path efficiency equals1 on its
successes while the ten failures cost24 steps each.

Selection used validation only:success,completion,fewer collisions,fewer all-episode
steps,earliest checkpoint. All21 checkpoints, including three ineligible initial
models, remain in unique run directories. No hidden A* fallback, held-out evaluation,
reward tuning or threshold change occurred. No Stage2-5 PPO comparison exists.

![Collision attempts](plots/collisions.png)
![Delivery completion](plots/completion.png)
![External reward](plots/reward.png)

Completion equals success in this single-delivery stage; the separate plot is supplied
for the requested metric, not presented as independent evidence. Native learned
inference averaged about0.30ms in this small CPU run. This is an instrumented software
measurement, not a deployment/hardware latency guarantee.
