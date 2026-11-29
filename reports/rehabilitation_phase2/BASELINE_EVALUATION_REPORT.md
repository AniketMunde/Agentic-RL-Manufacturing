# Baseline evaluation report

| Stage | Controller | Success | Completion | Mean reward v1 | Collisions/episode | Steps/episode | Timeout |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | random | 46.0% | 46.0% | -16.070 | 3.780 | 17.700 | 54.0% |
| 1 | always_stay | 0.0% | 0.0% | -2.400 | 0.000 | 24.000 | 100.0% |
| 1 | greedy | 100.0% | 100.0% | 9.722 | 0.000 | 2.780 | 0.0% |
| 1 | astar | 100.0% | 100.0% | 9.722 | 0.000 | 2.780 | 0.0% |
| 2 | random | 28.0% | 28.0% | -36.902 | 7.350 | 35.420 | 72.0% |
| 2 | always_stay | 0.0% | 0.0% | -4.000 | 0.000 | 40.000 | 100.0% |
| 2 | greedy | 100.0% | 100.0% | 10.455 | 0.000 | 5.450 | 0.0% |
| 2 | astar | 100.0% | 100.0% | 10.455 | 0.000 | 5.450 | 0.0% |
| 3 | random | 11.0% | 11.0% | -66.100 | 12.380 | 57.000 | 89.0% |
| 3 | always_stay | 0.0% | 0.0% | -6.000 | 0.000 | 60.000 | 100.0% |
| 3 | greedy | 42.0% | 42.0% | -160.602 | 32.340 | 37.520 | 58.0% |
| 3 | astar | 100.0% | 100.0% | 10.002 | 0.000 | 9.980 | 0.0% |
| 4 | random | 16.0% | 16.0% | -87.892 | 16.480 | 75.220 | 84.0% |
| 4 | always_stay | 0.0% | 0.0% | -8.000 | 0.000 | 80.000 | 100.0% |
| 4 | greedy | 43.0% | 43.0% | -219.091 | 43.840 | 48.510 | 57.0% |
| 4 | astar | 100.0% | 100.0% | 9.996 | 0.000 | 10.040 | 0.0% |
| 5 | random | 0.0% | 10.3% | -139.590 | 26.280 | 120.000 | 100.0% |
| 5 | always_stay | 0.0% | 0.0% | -12.000 | 0.000 | 120.000 | 100.0% |
| 5 | greedy | 9.0% | 23.0% | -520.586 | 103.470 | 110.860 | 91.0% |
| 5 | astar | 100.0% | 100.0% | 30.079 | 0.000 | 29.210 | 0.0% |

Each row uses the same 100 validation scenarios within its stage. Separate debugging
evaluations use16 scenarios/stage and are retained in `evidence/baselines.json`.
Total baseline episodes:2,320 across five stages, two roles and four controllers.
Baseline wall time:44.79s. Complete trajectories for the first
two successes/failures and per-scenario cost/provenance metrics are in the unique
campaign directory `runs/phase2/pilot_187a79bcd5144513931c2255acb9ab97`. Random uses one fixed independent
action stream per scenario; its46% Stage1 score is not an exact expectation over
all possible random policies. A pre-freeze run accidentally rewound its generator on
recovery; it is retained only as superseded evidence, not used in this table.

Always-stay calibrates no progress. Greedy chooses the minimum Manhattan successor
with fixed action-order tie breaking and no obstacle search; repeated collisions on
walls are counted to the finite horizon. A* uses only the same public v2 observation,
replanning from actual state. No oracle is needed for this full-information comparison;
none was implemented or mislabeled. All receive identical scenarios, budgets and
event schedules. Future schedules are public in dynamic full mode; this is a
known-schedule benchmark, not a predictive-learning result.

The canonical runner records bounded same-mission recovery with no controller
switching. PPO recovery reset is a no-op, so it does not rescue its behavior. A*
can explicitly wait through a known temporary block; those actions/costs are counted.
All controllers execute through RolloutRunner. No final-ID or shift scenario is run.
