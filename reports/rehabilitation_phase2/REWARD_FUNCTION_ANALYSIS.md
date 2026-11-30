# Reward function analysis

Written before PPO training. `reward_v1` remains time-.1/action, collision-5/event,
pickup+1, delivery+10. It is the only trained reward in protocol v1. All comparisons
use unchanged external success, deliveries, collisions and steps, never shaped return
as evidence of task improvement.

For a collision-free task with both pickup and delivery, return is11-.1T. For Stage1
navigation with an item already carried, return is10-.1T; its pickup reward is not
artificially awarded. Three full tasks return33-.1T. A timeout with no progress is
-.1H; a collision-heavy timeout withC rejected moves is-.1H-5C, plus actual task events.
Always-stay Stage1 returns-2.4 over24 actions; Stage2 returns-4 over40 when initial
pickup differs from robot. On the historical horizon200, no-progress waiting returns
-20 and collision on all200 actions returns-1020. Efficient successful behavior is
better than waiting, but local optimization may prefer waiting over collisions when
successful trajectories are rarely discovered. That is a hypothesis to diagnose,
not proof that a reward change is necessary.

The paired baseline reward/return measurements are in `evidence/baselines.json` and
the referenced unique run JSON files. Random Stage1 succeeds46/100, greedy and A*
100/100, stay0/100. Stage2 random succeeds28/100 and greedy/A*100/100. These conditions
give a measurable discovery opportunity without injecting demonstrations. Training
policy discovery frequency and gradient diagnostics will be measured independently.

An optional, untrained `potential_manhattan_v1` implements
F=gamma*Phi(next)-Phi(current), with gamma=.99 matching PPO. Phi is negative remaining
ordered mission Manhattan length divided by rows+cols-2. It uses public robot/task
coordinates and carrying/status only; it does not query a privileged shortest path
or future simulator state. It may be a poor guidance heuristic around walls.
Phi is zero at both successful absorption and observed finite-budget timeout.
The training adapter disables SB3 artificial time-limit continuation at that finite
task boundary. Tests verify exact discounted telescoping, terminal/timeout handling,
and external-reward logging. With these conditions, the discounted shaping sum adds
the initial-state constant -Phi(s0); this does not guarantee faster function-approximation
learning. See [Ng, Harada and Russell's potential shaping construction](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf).

No shaped policy, reward sweep, or reward-dependent benchmark edit is included in
this pilot. A future matched-seed shaping experiment requires a new protocol/budget.
