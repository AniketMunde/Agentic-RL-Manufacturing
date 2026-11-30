# Publication-copy verification and test scopes

The actual isolated release worktree was tested using the supported existing
Python3.10 CPU runtime. No package installation or learning run was performed.

| Invocation | Passed | Skipped | Failures/errors | Warnings |
| --- | ---: | ---: | ---: | ---: |
| `python -B -m pytest src/tests -q` |130|1|0|19|
| Same suite with `--research-archive="<PRIVATE_RESEARCH_CHECKOUT>"` |131|0|0|19|

The one explicit `private_archive` test checks the original checkpoint/results,
all original audit files and every archive member against original hashes. It is
not replaced with checks against sanitized copies. Its original assertions remain;
the input root is an explicit optional argument. The default skip is documented
because the archive is intentionally unavailable in a public clone. An owner-supplied
original archive exercised this test successfully in the actual release worktree.

Four publication test adaptations avoid leaking private material or depending on
unpublished weights: temporary synthetic unversioned files test rejection before
PPO.load; the original preservation test accepts the optional private root; scenario
tests hash every distributed payload and verify withheld files are absent while
validating their manifest identities/hashes. Layout/reward/grounding/recovery/API/UI
and numerical behavior assertions remain in place. No test is silently disabled.

`experiments/reproduce_baselines.py --stage 1 --role validation` was executed in
the release worktree and reproduced random46%,stay0%,greedy100%,A*100% on the same
100 validation missions. It writes fresh ignored outputs and never trains. The
original PPO metrics are published historical evidence, not retraining claims.

The suite verifies imports, environment transitions, observation bounds, A*/BFS,
grounded mission execution, same-mission recovery costs, FastAPI HTTP isolation,
Streamlit AppTest consistency, checkpoint compatibility, budgets and authorization.
PPO.learn is forbidden during every unit test. Additional publication verification
checks manifest/hash consistency, portable README links, frozen protocol integrity,
metadata, held-out omission, original-file preservation and new Git object ancestry.

A new graphical-browser session was not claimed for the publication copy. Headless
Streamlit behavior was tested directly; the earlier research browser result remains
clearly labeled historical. Fresh-machine installation and cross-platform execution
remain unverified. Dependency pins/lock match the supported installed environment.
