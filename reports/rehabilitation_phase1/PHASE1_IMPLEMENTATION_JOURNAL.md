# Implementation journal

## 2026-11-29 - preservation and reproduction

- Read the supplied Phase 0/1 request, original audit chapters, source and original evidence inventory. Current HEAD remains ab62bdaacfe5fe227d92769b406758b987884f82. Working tree initially contains only the earlier untracked reports directory; no application differences from the audit were detected.
- Preserved 264 original files in artifacts/historical_v1/snapshot.zip (29,302,428 bytes), with per-member SHA-256 and archive hash. This includes every original audit/diagnostic artifact, all tracked source/bytecode, PPO checkpoint and CSV/NPY/PNG results. Archive is excluded from Git; original files remain in place.
- Branch creation first failed because the permission profile makes .git read-only. Requested the required filesystem escalation and successfully created rehabilitation/phase1. No commits, resets, history edits or push were performed.
- Python 3.10.11 has core declared versions and httpx 0.28.1 already installed; no dependency installation was necessary. Original checkpoint needs the separate Python 3.13 stack. Reproduction evidence is written only under this new rehabilitation report directory.

## Core implementation and first validation

- Added typed task/scenario/state/action/result/recovery/provenance contracts, named-location grounding and observation v2. Full mode exposes task order/status, active goal, timer state, remaining effective budget and the predrawn schedule; partial mode deliberately masks timer/schedule information.
- Retained A* search and added structured route outcomes. Both controller interfaces now use the same observation-based action method; it replans from actual state instead of consuming stale waypoints.
- Added one rollout runner and stateless execution service; CLI, API, dashboard and legacy adapters delegate to them. Recovery waits/replans/invalidates or explicitly switches/aborts without resetting mission state. Reward v1 numerical coefficients are retained and individually logged.
- First focused contract/environment suite: 42 passed. First complete rehabilitation suite: 90 passed, 1 failed. The failed test incorrectly expected a detour to a goal cell that was itself dynamically blocked; the controller correctly returned temporarily_blocked. Revised the test to block an intermediate waypoint on a rectangular grid so it actually verifies route invalidation/detouring. No application algorithm was weakened to satisfy this assertion.
- Additional review found that an external runner cutoff must be observable. Added an effective execution budget to state and observation, enforced its truncation in the environment, and retained the original horizon for fixed tensor dimensions/schedule indexing.
- Generated 64 serialized scenarios: development 8, training 32, validation 8, final_test 16. No final-test-bank rollout was executed. Added an explicit held-out evaluation guard.
- Existing Python 3.10 environment: pip check reports no broken requirements. Dependency closure contains 87 installed packages with no unsatisfied active requirement. Removed unused optional LLM/vision/networkx direct requirements; added the already installed httpx test dependency. No package installation/upgrade took place.

## Evidence-report generation correction

- The first acceptance-report generator stopped while parsing the warning count: PowerShell redirection had encoded pytest stdout as UTF-16, while the reader assumed a default text encoding. Corrected the report tool to recognize the BOM. The original generator traceback is retained as finalization_initial_stderr.txt. This was an evidence-reader defect, not a source/test failure; no acceptance was declared on that incomplete pass.

## Final validation and acceptance

- Final suite: 103 passed, zero failures/errors/skips, 19 retained warnings, 30.77s.
- Actual loopback TCP uvicorn requests passed, in addition to TestClient integration and two headless Streamlit script tests. No graphical browser test was claimed.
- Exact default configuration constructed/forwarded an untrained 218118-parameter CPU policy with four vector slots; num_timesteps stayed zero. No model was saved or trained.
- Archived-source recovery follow-up independently confirmed fresh-scene retry and omitted total retry costs, while all original live audit/artifact hashes remained unchanged.
- Scenario metadata was finalized before freeze; starts/tasks/obstacles/seeds/budgets/schedules did not change. The frozen bank has 64 records and no actual final-test-bank rollout.
- Normalized only new/modified source final newlines after Git whitespace checks; final diff --check is clean.
- Acceptance gates A-J: A=PASS, B=PASS, C=PASS, D=PASS, E=PASS, F=PASS, G=PASS, H=PASS, I=PASS, J=PASS. Outcome: PHASE 1 ACCEPTED.
- No dependencies installed, no commit/push/history rewrite, no PPO/world-model training, no original results overwritten.

## Final handoff quality check

- Rechecked all 264 archive members and original protected live hashes; all eleven required reports are present. Refreshed the inventory to include itself and the final quality-check tool: 150 new phase files, plus six separately listed ignored run-output files. Tracked diff remains 21 modified files. Git whitespace validation passed. Clarified the pre-edit native-warning shell-status wording without attributing an unverified cause. No application changes or additional test/training runs were made after the 103-test acceptance suite.
