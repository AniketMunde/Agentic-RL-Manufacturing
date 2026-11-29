# Phase 0 baseline manifest

Date: 29 November 2026. Original HEAD: `ab62bdaacfe5fe227d92769b406758b987884f82`.
Initial branch: `main`. Initial status: only the previous untracked `reports/`
directory. Hash comparison found no differences in the 68 files protected by the
original audit. No later commit/application change had occurred before this phase.

The manifest's `status_before` was captured after creating the new preservation
directory but before source changes, so it also includes this phase's own untracked
`artifacts/` directory. It is not evidence of a pre-existing application change.

`artifacts/historical_v1/baseline_manifest.json` records the exact original commit,
branch/status, interpreter/dependency versions, observation/action/reward schemas,
per-file byte lengths/SHA-256 and snapshot SHA-256. `snapshot.zip` contains 264
original files: all 61 tracked files, seven model/result artifacts, and the complete
196-file audit/diagnostic/report tree. The archive is 29,302,428 bytes and is ignored
by Git to avoid duplicating a large binary in version control. Original files remain
independently inspectable in their original locations; the archive contains the
original source too, even though the live source is now deliberately modified.

The original checkpoint is explicitly a **historical unsuccessful PPO controller**.
Its v1 observation is `(10,10,4)` float32: merged occupancy, pending pickups, active
dropoff while carrying, robot. Action schema `grid_actions_v1` is up/down/left/right/
stay mapped 0..4. Reward schema `reward_v1` has time -.1, collision -5, pickup +1 and
delivery +10. These numerical coefficients remain unchanged in Phase 1.

The historical artifact stack is documented separately in
`artifacts/historical_v1/HISTORICAL_RUNTIME.md`. Development uses the already
installed Python 3.10.11 stack; historical weights are not treated as compatible.

Branch `rehabilitation/phase1` was created after preservation. The first branch
creation attempt hit the environment's read-only `.git` permission; the required
escalation succeeded. No commit, reset, rebase, checkout replacement or push was
performed. The final preservation report verifies original checkpoints, results,
audit evidence and every archived source member independently.
