# Historical artifact verification

Final verification: **PASS**.

- Original live model/result files: 7.
- Original live audit/report/diagnostic files: 196.
- Protected original live hashes checked: 203; changed: 0.
- Every historical archive member checked: 264; mismatches: 0.
- Snapshot archive SHA-256: `ea3341da0787129a509684c16e90673f4606b7ee73a1927b731f2260948d3585`; matches original baseline manifest.
- Original unsuccessful PPO SHA-256: `5c2569d78c405e1a8123d7d96ea797c2733372b6591fa1476edab27a98b0698b`.

Source changes in the live tree are intentional Phase 1 work. The archive preserves
their original versions independently. Original checkpoints, CSV/NPY/PNG results,
all fourteen audit chapters, integrated reports/PDFs and original diagnostics/evidence
remain unchanged. The large snapshot is excluded from Git; no history rewrite or
push occurred. Exact per-file records remain in the original baseline manifest and
`evidence/historical_verification.json`.

An isolated follow-up executed archived v1 recovery source without changing live
source or old evidence: 2 resets sampled different scenes,
two actual steps were represented by an original average of one step. This check
corroborates the pre-edit source/audit finding; it was run after rehabilitation in
a temporary copied source tree, unlike the eight probes run before application edits.
Temporary cleanup was bounded to this report's evidence directory.
