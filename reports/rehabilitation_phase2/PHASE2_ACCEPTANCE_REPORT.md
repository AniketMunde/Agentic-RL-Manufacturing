# PHASE 2 PILOT PARTIALLY ACCEPTED — FURTHER DIAGNOSTICS REQUIRED

PPO learned useful single-goal navigation, but the across-seed98% engineering
criterion failed. Selected validation success:100%,100%,90%; actual73,728 collected
transitions. **Stage2 did not run. Stages3-5 were baseline-validated, not PPO-trained.**

| Gate | Criterion | Status |
| --- | --- | --- |
| A | Phase1 preservation | PASS |
| B | Regression correctness | PASS |
| C | Experiment reproducibility | PASS with documented seed-annotation deviation D1 |
| D | Meaningful Stage1 learning >=80% all seeds | PASS |
| E | Preregistered Stage1 engineering success >=98% all seeds | FAIL |
| F | Behavioral diagnostics and failure visibility | PASS |
| G | Scientific integrity | PASS |
| H | CPU/resource compliance | PASS |
| I | Honest reporting | PASS |

Engineering infrastructure passes its preservation/reproducibility/regression checks.
Pilot learning sanity passes the frozen80%-and-random-margin criterion. Robust
Stage1 policy-quality acceptance and full curriculum acceptance do not pass. Two
seeds individually meet98%; that cannot substitute for the all-three rule.

| Training seed | Selected at | Validation success | Completion | Collisions/episode | Steps all | Timeout | Stay | Path efficiency (success only) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 16384 | 100.0% | 100.0% | 0.000 | 2.780 | 0.0% | 0.0% | 1.000 |
| 202 | 12288 | 100.0% | 100.0% | 0.000 | 2.780 | 0.0% | 0.0% | 1.000 |
| 303 | 16384 | 90.0% | 90.0% | 0.000 | 4.790 | 10.0% | 0.0% | 1.000 |

The selected policies have no fallback. All21 model hashes match manifests; loading
the three selected files reproduces all300 task/action/cost outcomes. No final-ID,
shift or original held-out scenario was executed. The protocol/hash is unchanged.
Reward v1 was the only trained variant; optional shaping was tested arithmetically.
Historical203 live artifact/audit hashes and328 Phase1 protected hashes pass.
No historical checkpoint/result/report was changed. Python3.10 CPU dependencies
were retained without installation. The final handoff suite passes131 tests,19 warnings.
Native Chrome dashboard mission validation also passes; it is not PPO UI validation.

Final protocol audit found a redundant Stage 2 seed annotation mismatch caused by
duplicate filtering. Stage 1's actual seed list matches exactly; Stage 2 PPO was
never run. The pretraining frozen bank/hash, every scenario and the original
protocol remain unchanged. The full effective Stage 2 seed list and correction
are recorded in `PROTOCOL_DEVIATIONS.md` and `evidence/protocol_deviations.json`.
Gate C is explicitly qualified by that metadata defect; future protocols must
derive seed lists from the bank rather than assuming contiguous indices.

Phase1 was committed locally at3231d36 with byte-preservation correction7647441;
both commits retain history. Phase2 training source is commit e8f4058 on
rehabilitation/phase2. A failed staged-byte check did not stop the first command
sequence; the additional correction commit and verified hashes are recorded in the journal.
No GitHub push or history rewrite occurred. Raw models/logs/trajectories stay in
unique ignored run directories; compact manifests/metrics/hashes and reports are
reviewable in this directory. `evidence/artifact_index.json` inventories the outputs.

Remaining blockers:seed303's10 collision-free oscillatory timeouts; no trained
pickup/delivery, obstacle/dynamic or multi-task stage; only three training seeds;
repeated validation selection and empty-layout compositional overlap; fixed-shape
models cannot directly consume the larger-grid shift definitions. No fresh-machine
install or real robot/driving/safety validation was performed. No causal ablation
establishes why the historical policy failed or which single correction enabled
the current simpler learning result.

Recommended next step:review the seed303 failed trajectories, then preregister one
matched-seed Stage1 intervention (potential-based Manhattan shaping or entropy bonus,
separately) under a new explicit protocol. Do not spend the unused budget or advance
the curriculum automatically. Phase3 is proposed only, not implemented.
