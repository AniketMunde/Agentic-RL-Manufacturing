# Phase 2 regression report

Phase1 reverification:103 passed,0 failures/skips,19 warnings. Initial focused new
suite:24 passed,3 failed. Those failures exposed Windows unlink-while-open in the
budget lock and missing64-bit ctypes handle signatures for resource measurement.
Both were fixed before protocol freeze or PPO training; no tests were weakened.

Full pretraining suite:130 passed,0 failures/errors/skips,19 warnings. Full postrun
suite: **130 passed, 0 failures,
0 errors, 0 skipped**,19 warnings,
JUnit runtime6.446s. JUnit XML files are under evidence.
The27 new cases include parameterized cases and extend the existing103; no arbitrary
coverage percentage is claimed.

A final seed-ledger audit added one further regression for the documented untrained
Stage 2 annotation mismatch (D1). The handoff suite now passes **131 tests, zero
failures/errors/skips, 19 warnings**; runtime 4.98 seconds. `handoff_tests.xml` is
the final suite record. The earlier 130-test records remain unchanged as evidence.
No training code or experimental conditions changed after the 130-test run.

New behavior validated:five curriculum configurations, typed observation bounds and
initial carrying, pair/triple/layout-family separation,820 bank hashes/duplicate keys,
held-out role rejection, RNG continuity through recovery, potential shaping and
discounted telescoping, timeout absorption/no SB3 bootstrap, external reward accounting,
actual baseline behavior/provenance, conservative budget reservations/duplicates/caps,
stage progression/authorization guards, actual untrained checkpoint save/load and
curriculum compatibility,305-feature/47,878-parameter preprocessing/backward gradients,
all-vector diagnostics, nonfinite logging and checkpoint selection tie breaking.
The default training command still refuses to train; tests themselves forbid PPO.learn.

Additional postrun acceptance checks verified21 actual checkpoint hashes/manifests,
exact selected-policy reload replay on100 validation scenarios each,328 Phase1
protected hashes,203 original live hashes and the historical archive. These are
artifact/integration checks, not extra pytest case-count inflation.

Browser validation used real local Streamlit in native Chrome because the browser
access host was unavailable. The displayed mission StorageA(1,1)->AssemblyB(8,8)
completed16 steps,reward9.4,zero collisions,one delivery,effective A*,fallback=false,
termination=success. Grid, task/action tables and result were visually observed.
The created tab and temporary server were closed. This is an actual browser check;
headless AppTest coverage is separately retained. It did not display a trained PPO
policy or validate dynamic-PPO navigation. Existing warning categories remain visible.
