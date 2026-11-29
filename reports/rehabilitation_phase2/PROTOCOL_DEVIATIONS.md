# Protocol deviations and corrections

## D1: Stage 2 validation seed annotation

Discovered during final post-run audit. The frozen protocol incorrectly lists
contiguous Stage 2 validation indices0..99. Bank generation had skipped duplicate
geometry/mission combinations. The actual100 scenario records, identities and
hashes were already frozen in `scenarios/phase2_v1/manifest.json` before training;
that exact manifest hash is part of the original frozen protocol.

Nominal seeds absent from the bank: [2300035, 2300054, 2300069, 2300079, 2300086].
Replacement seeds present in the bank: [2300101, 2300102, 2300103, 2300104, 2300105].
The complete original and effective100-seed lists are retained in
`evidence/protocol_deviations.json`.

Stage 1's100 validation seeds match the preregistration exactly. No Stage 2 PPO
training or selection occurred, so learning outcomes, thresholds, checkpoint
selection and progression are unaffected. Stage 2 baseline measurements used the
original frozen bank and remain reproducible from its manifest. The bank and
preregistered JSON/Markdown/hash have not been edited. No scenario was changed,
replaced after learning, or moved between roles; the correction concerns the
protocol's redundant annotation of an already-fixed bank.

Gate C is qualified by this documented metadata defect. Current Stage 1 execution
is reproducible, but a future protocol must derive exact seed lists from the bank
and validate them before any training. No retroactive claim that the original
annotation was correct is made. A regression check now compares all stage seed
lists against the manifest and requires this specific untrained-stage exception
to be explicit. This is an additional postrun test, not a new experiment.
