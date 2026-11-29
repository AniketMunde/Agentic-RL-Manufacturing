"""Record a discovered seed-annotation discrepancy without changing frozen conditions."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[3]
R=ROOT/'reports/rehabilitation_phase2'
protocol=json.loads((R/'protocol_v1.json').read_text())
bank=json.loads((ROOT/protocol['bank_manifest']).read_text())
actual=sorted(e['seed'] for e in bank['entries'] if e['stage']==2 and e['role']=='validation')
declared=protocol['validation_seeds']['2']
record={'id':'D1','discovered':'Post-run final protocol audit','type':'Pre-existing Stage2 seed annotation mismatch',
        'stage':2,'original_declared_validation_seeds':declared,'actual_frozen_bank_validation_seeds':actual,
        'declared_but_not_in_bank':sorted(set(declared)-set(actual)),
        'bank_but_not_in_declared':sorted(set(actual)-set(declared)),
        'cause':'create_bank skips duplicate geometry/mission keys; protocol generator incorrectly assumed contiguous indices',
        'training_affected':False,'stage2_trained':False,'stage1_seed_lists_exact':True,
        'bank_modified':False,'protocol_modified':False,'effective_baseline_conditions':'Original frozen bank manifest and per-scenario hashes',
        'remedy':'Add explicit correction ledger now; future protocols must derive exact seeds from manifest entries, not index ranges'}
with (R/'evidence/protocol_deviations.json').open('x',encoding='utf-8') as stream:json.dump([record],stream,indent=2)
text=f'''# Protocol deviations and corrections

## D1: Stage 2 validation seed annotation

Discovered during final post-run audit. The frozen protocol incorrectly lists
contiguous Stage 2 validation indices0..99. Bank generation had skipped duplicate
geometry/mission combinations. The actual100 scenario records, identities and
hashes were already frozen in `scenarios/phase2_v1/manifest.json` before training;
that exact manifest hash is part of the original frozen protocol.

Nominal seeds absent from the bank: {record['declared_but_not_in_bank']}.
Replacement seeds present in the bank: {record['bank_but_not_in_declared']}.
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
'''
with (R/'PROTOCOL_DEVIATIONS.md').open('x',encoding='utf-8') as stream:stream.write(text)
print(json.dumps({'id':'D1','stage1_affected':False,'stage2_training_occurred':False,
                  'missing_declared':record['declared_but_not_in_bank'],'replacement_bank':record['bank_but_not_in_declared']},indent=2))
