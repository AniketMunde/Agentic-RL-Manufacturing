# Policy failure analysis

Seed303 selected at16,384 transitions fails10/100 validation missions, all by the
24-step finite budget. It uses no stay actions and no collision attempts on this
selected bank. Zero collisions therefore does not establish reliable task completion.
Its mean two-step oscillation fraction across episodes is8.83%.

| Scenario seed | Start | Goal | Steps | Collisions | Stay | Two-step oscillation fraction |
| --- | --- | --- | --- | --- | --- | --- |
| 1300009 | [0, 3] | [3, 3] | 24 | 0 | 0.0% | 0.870 |
| 1300020 | [1, 0] | [3, 3] | 24 | 0 | 0.0% | 0.913 |
| 1300034 | [3, 1] | [3, 3] | 24 | 0 | 0.0% | 0.870 |
| 1300037 | [1, 2] | [3, 3] | 24 | 0 | 0.0% | 0.957 |
| 1300049 | [0, 2] | [3, 3] | 24 | 0 | 0.0% | 0.913 |
| 1300052 | [2, 0] | [3, 3] | 24 | 0 | 0.0% | 0.870 |
| 1300053 | [1, 1] | [3, 3] | 24 | 0 | 0.0% | 0.870 |
| 1300072 | [2, 1] | [3, 3] | 24 | 0 | 0.0% | 0.913 |
| 1300083 | [0, 0] | [3, 3] | 24 | 0 | 0.0% | 0.826 |
| 1300096 | [0, 1] | [3, 3] | 24 | 0 | 0.0% | 0.826 |

The first two failed trajectories are selected by fixed scenario order, not visual
preference. Scenario1300009 starts(0,3),goal(3,3), then cycles between(2,1) and(2,2).
Scenario1300020 starts(1,0),goal(3,3), then cycles between(1,2) and(2,2). Every action,
state, reward and boundary remains in the referenced validation JSON. All other
failure rows are retained, so the illustrations cannot hide their frequency.

![First two failures](plots/representative_failures.png)

The current deterministic recovery recognizes collisions and unchanged positions,
not movement oscillation; these cycles produce no recovery decision. Adding a
fallback would mask the pure-policy result, so none is allowed. The final-stage
validation curve for seed303 plateaus around88-90% despite improving value statistics.
Lower loss or reward alone is insufficient for the98% engineering target.

Meaningful goal-directed learning is experimentally established in this simpler v2
setting:all seeds improve substantially over their initial policies and random
baseline, and successful paths are shortest. Generalized pickup, obstacles, dynamics,
multiple tasks and uncertain observations remain untrained. Insufficient budget,
representation bias, deterministic action ties and exploration are hypotheses;
no controlled ablation isolates their contributions. Correct observation alone is
not proven sufficient to meet a robust across-seed target.
