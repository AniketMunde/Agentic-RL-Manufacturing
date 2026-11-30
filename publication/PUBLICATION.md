# Sanitized publication snapshot

This branch publishes a reviewed copy of the research implementation. Its direct
base is remote `main` commit `7f1f5a70688f92edd3d16e6f23ffb205e5e02073`. The source
research checkout remains at `d581142bfb04beaa2096152141f0782824d6642f`. None of the
rehabilitation commits is an ancestor of this release branch.

`manifest.json` records included, sanitized, adapted and excluded files. Each copied
file has an original research SHA-256 and a publication-copy SHA-256. A sanitized
or publication-adapted copy is **not** claimed to be byte-identical. Original
research files, archives, reports, protocols, raw logs and all21 weights remain
unchanged locally. No metrics, thresholds, seeds or scientific conclusions changed.

Local user/interpreter paths are replaced by `[LOCAL_USER_PROFILE]` or `[LOCAL_PATH]`.
These are explicit placeholders, not executable installation commands or invented
measurements. Unnecessary machine identifiers and raw JUnit logs are omitted.
Published plots contain only scientific data/labels; their PNG metadata and pixels
were inspected. PDFs and generated review screenshots are not distributed.

The original Phase2 protocol JSON/hash and both frozen bank manifests are unchanged.
Public scenario files remain byte-identical; 256 held-out payload files are withheld
(16 original final-test and240 Phase2 final-ID/shift). Their identities and hashes
remain in the manifests. Public generator/seed transparency means this is payload
withholding, not a cryptographic guarantee that scenarios cannot be reconstructed.
No held-out rollout was performed during publication.

Historical report statements describe the research workspace at their recorded
stage. Some refer to raw artifacts or workflow tools intentionally excluded here;
those references are provenance, not promises of public downloads. The publication
test scopes are explained in `TESTING.md` and measured in `validation.json`.
The reproducible baseline entry point requires no model weights and never trains.

## Existing remote ancestry and repository-wide limits

Remote main's already-public ancestry contains older IDE files, bytecode with local
build paths, and an unsuccessful historical model/result set. The release tip removes
those files; existing remote history was not rewritten. The remote rehabilitation
branch atd581142 was already present before this publication task and has not been
modified or deleted. A clean release branch does not retroactively remove information
from those other refs or historical commits. Repository-wide cleanup would be a
separate owner decision, outside this no-rewrite publication workflow.

## Licensing and weights

No raw model weights are distributed because their redistribution rights have not
been confirmed. Selected checkpoint manifests/hashes remain available. The historical
v1 policy is unsuccessful and incompatible with the new observation contract.
No project-wide software license has been invented. `THIRD_PARTY_NOTICES.md`
preserves Stable-Baselines3's MIT attribution and upstream notice.

Status remains **PHASE 2 PILOT PARTIALLY ACCEPTED — FURTHER DIAGNOSTICS REQUIRED**.
The trained result covers only empty4x4 single-goal navigation. Stage2-5 PPO training,
learned world models, driving validation, production readiness and automotive safety
have not been established. Publication ran no new PPO training or Phase2B work.
