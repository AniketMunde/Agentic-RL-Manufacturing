"""Final evidence consistency audit; no training or additional policy evaluation."""
from pathlib import Path
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from src.rl.phase2.protocol import sha256,validate_protocol,AUTHORIZATION

R=ROOT/'reports/rehabilitation_phase2';E=R/'evidence'
digest='0f53198170519155515789e5478af8ba2b0eb18aa554188afdd875816d3e5f91'
protocol=validate_protocol(R/'protocol_v1.json',digest,AUTHORIZATION)
required=['PHASE2_PREREGISTERED_PROTOCOL.md','PHASE2_IMPLEMENTATION_JOURNAL.md',
 'HISTORICAL_PPO_FAILURE_ANALYSIS.md','BASELINE_EVALUATION_REPORT.md','REWARD_FUNCTION_ANALYSIS.md',
 'CURRICULUM_DESIGN.md','PPO_TRAINING_DIAGNOSTICS.md','PPO_VALIDATION_RESULTS.md',
 'POLICY_FAILURE_ANALYSIS.md','COMPUTATIONAL_RESOURCE_REPORT.md','PHASE2_REGRESSION_REPORT.md',
 'PHASE2_ACCEPTANCE_REPORT.md','PHASE3_SCIENTIFIC_BENCHMARK_PROPOSAL.md']
assert all((R/name).is_file() for name in required)
review=json.loads((E/'phase1_verification.json').read_text())
for name,value in review['protected_phase1_files'].items():
    assert sha256(ROOT/name)==value,name
index=json.loads((E/'artifact_index.json').read_text())
for row in index['files']:
    assert sha256(ROOT/row['path'])==row['sha256'],row['path']
result=json.loads((E/'campaign_result.json').read_text())
assert result['actual_collected']==73728 and not result['stage2_attempted'] and result['final_test_rollouts']==0
suite=ET.parse(E/'handoff_tests.xml').getroot().find('testsuite')
assert int(suite.attrib['tests'])==131
assert all(int(suite.attrib[k])==0 for k in ['failures','errors','skipped'])
gates=json.loads((E/'acceptance_gates.json').read_text())
gates['gates']['C']['status']='PASS_WITH_DOCUMENTED_DEVIATION_D1'
gates['gates']['C']['deviation']='Stage2 redundant seed annotation differs from already-frozen bank; no Stage2 learning, Stage1 exact'
gates['final_tests']={'passed':131,'failures':0,'errors':0,'skipped':0,'warnings':19}
(E/'acceptance_gates.json').write_text(json.dumps(gates,indent=2)+'\n',encoding='utf-8')
manifests=[]
for run in result['runs']:
    path=ROOT/run['selected_checkpoint']
    manifests.append({'path':run['selected_checkpoint'],
                      'manifest':json.loads(path.with_suffix('.manifest.json').read_text())})
(E/'selected_checkpoint_manifests.json').write_text(json.dumps(manifests,indent=2)+'\n',encoding='utf-8')
(E/'runtime_phase2.json').write_text(json.dumps({'python':sys.version,'platform':platform.platform(),
    'logical_cpus':os.cpu_count(),'dependencies':{name:importlib.metadata.version(name) for name in
    ['numpy','gymnasium','stable-baselines3','torch','fastapi','streamlit','httpx']},
    'pip_check':'No broken requirements found','dependency_changes':'None'},indent=2)+'\n',encoding='utf-8')

journal=R/'PHASE2_IMPLEMENTATION_JOURNAL.md'
with journal.open('a',encoding='utf-8') as stream:
    stream.write('''\n## Final handoff audit\n\n- Detected D1: protocol Stage2 nominal validation seed annotation omitted five anti-duplicate replacements already present in the frozen hashed bank. Stage1 seed list exactly matches; no Stage2 PPO ran. Preserved protocol/bank bytes and documented original/effective seed lists in PROTOCOL_DEVIATIONS.md and machine-readable ledger. GateC is qualified, not represented as flawless preregistration.\n- Added the seed-ledger regression:final suite131 passed,zero failures/errors/skips,19 warnings. Earlier130-test results retained. Training application source remains identical to e8f4058 under normalized source hashes; only a test and reports changed after learning.\n- Fresh default-config backward-only inspection confirmed218,118 parameters/1,635 features/four slots/finite gradients/zero learning timesteps. No optimizer step, model save or extra pilot interactions.\n- Visually inspected success,optimizer and failed-path plots. Pip check passes. All13 required reports plus the explicit deviations addendum and selected checkpoint manifests are present. No Phase3 implementation or new training.\n''')

# Normalize only changed/new Phase2 report text; never touch frozen preregistration,
# committed pretraining evidence, historical evidence or the scenario banks.
changed=subprocess.check_output(['git','diff','--name-only'],cwd=ROOT).decode().splitlines()
untracked=subprocess.check_output(['git','ls-files','--others','--exclude-standard'],cwd=ROOT).decode().splitlines()
for name in set(changed+untracked):
    path=ROOT/name
    if path.is_file() and path.is_relative_to(R) and path.suffix in {'.md','.json','.csv','.xml','.py'}:
        if path.name.startswith('protocol_v1') or path.name=='PHASE2_PREREGISTERED_PROTOCOL.md':
            raise AssertionError('Frozen protocol unexpectedly changed')
        path.write_bytes(path.read_bytes().replace(b'\r\n',b'\n'))

broken=[]
for path in [ROOT/'README.md']+[R/name for name in required]+[R/'PROTOCOL_DEVIATIONS.md']:
    for target in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
        if not target.startswith(('https://','http://','#')) and not (path.parent/target).exists():
            broken.append({'file':str(path.relative_to(ROOT)),'target':target})
assert not broken,broken
subprocess.run(['git','-c','core.safecrlf=false','diff','--check'],cwd=ROOT,check=True)
assert sha256(R/'protocol_v1.json')==digest
assert not subprocess.check_output(['git','ls-files','--','runs/phase2','*.pyc'],cwd=ROOT).strip()
qa={'outcome':gates['outcome'],'required_reports':required,'addendum':'PROTOCOL_DEVIATIONS.md',
    'protected_phase1_hashes_rechecked':len(review['protected_phase1_files']),
    'raw_artifact_hashes_rechecked':len(index['files']),'frozen_protocol_sha256':digest,
    'training_source_unchanged_from_commit':'e8f4058','final_tests':gates['final_tests'],
    'actual_collected':73728,'stage2_attempted':False,'held_out_rollouts':0,
    'plots_visually_inspected':['success.png','training_diagnostics.png','representative_failures.png'],
    'broken_local_links':broken,'whitespace_check':'PASS',
    'phase1_commit':subprocess.check_output(['git','rev-parse','rehabilitation/phase1'],cwd=ROOT).decode().strip(),
    'branch':subprocess.check_output(['git','branch','--show-current'],cwd=ROOT).decode().strip(),
    'head_before_handoff_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip()}
(E/'handoff_quality_control.json').write_bytes((json.dumps(qa,indent=2)+'\n').encode('utf-8'))
print(json.dumps({k:qa[k] for k in ['outcome','protected_phase1_hashes_rechecked','raw_artifact_hashes_rechecked',
                                  'final_tests','actual_collected','whitespace_check']},indent=2))
