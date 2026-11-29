# Phase 2 implementation journal

## Verification and pretraining review

- Re-ran Phase 1: 103 passed, 19 warnings. Preserved all historical and Phase 1 evidence hashes.
- Reviewed 406 original/current paths, parsed all Python, identified absolute paths in immutable diagnostics, untracked 36 existing bytecode files without deleting local copies, and ignored 122 duplicate PDF QA renders retained in the snapshot.
- Created Phase 1 local commit 3231d36. A staged-byte check had failed but the command sequence still committed; corrected line-ending normalization in append-only commit 7647441, then verified all 206 committed evidence blobs against live bytes. No history rewrite or push.
- Created rehabilitation/phase2 and separately versioned curriculum bank, leaving the 64-scene bank unchanged.
- During baseline review, detected that canonical recovery resets rewound the new random baseline RNG. Corrected reset to preserve its generator stream; the first campaign is retained as superseded pre-freeze evidence and will not be used for comparisons. No PPO training or protocol freeze has yet occurred.

## Pretraining validation and freeze

- First new focused suite:24 passed,3 failed. Failures exposed a Windows open-lock unlink defect and missing ctypes64-bit process-handle signatures; fixed both before freezing or training. Full suite then passed130 tests,19 warnings. No test called PPO.learn.
- Corrected paired baselines complete on16 debugging and100 validation scenarios per stage, five stages. Stage1 random46%, stay0%, greedy/A*100%; Stage2 random28%, greedy/A*100%. A*100% for stages3-5; thresholds retained.
- Frozen protocol v1 SHA256:0f53198170519155515789e5478af8ba2b0eb18aa554188afdd875816d3e5f91. Three reference-reward seeds101,202,303; exact24,576 collected transitions each. Stage2 only if all three meet98%; no Stage3-5 training, shaped training or final-bank rollout.
- Added explicit finite-budget absorbing training adapter, compatibility guard for curriculum-specific checkpoints, conservative reservation ledger, full-vector diagnostics, source/config/lock hashes and checkpoint selection rules. Historical and Phase1 reports/banks untouched.
