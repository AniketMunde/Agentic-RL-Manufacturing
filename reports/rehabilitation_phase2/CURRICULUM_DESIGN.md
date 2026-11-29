# Curriculum design and actual progression

| Stage | Grid | Tasks | Nominal/effective budget | Success threshold | Actual PPO status |
| --- | --- | --- | --- | --- | --- |
| 1 | 4x4 | 1 | 40/24 | 98.0% | Attempted: all3 learned;2/3 meet engineering threshold |
| 2 | 4x4 | 1 | 40/40 | 95.0% | Not trained |
| 3 | 6x6 | 1 | 60/60 | 90.0% | Not trained |
| 4 | 6x6 | 1 | 80/80 | 85.0% | Not trained |
| 5 | 6x6 | 3 | 120/120 | 80.0% | Not trained |

Stage1 starts with the task already picked, at its pickup coordinate; the sole
learning objective is delivery navigation. No pickup reward is inserted. Stage2
would start pending and learn pickup then delivery. Identical H40/task-count/grid
keeps these two input contracts and neural architecture compatible. A Stage2 run
would warm-start same-seed selected Stage1 weights and optimizer, record its parent
and charge all parent/new transitions. This branch was not executed because one
Stage1 seed missed98%. Later stages are implemented and baseline-validated only.

The bank contains820 records:500 validation,80 debugging,120 final-ID and120 shift.
Final definitions are hash-checked but forbidden by the Phase2 execution guards.
The old64-scene bank is unchanged. Training seed namespaces and ordered-pair/triple
separation are in the frozen protocol. Stage3-5 training uses horizontal walls and
validation uses vertical walls; a layout family shift is explicit. Empty maps share
topology by design. No family-independent robotics generalization is established.

Shift definitions use larger grids. Their observation shapes therefore differ from
the fixed flattened policy: **they are definitions, not a claim that this checkpoint
can be evaluated on them unchanged**. Before any later shift benchmark, define a
separately versioned shape-compatible shift or explicitly justified policy interface;
do not silently alter this frozen bank. No held-out result was inspected.
