"""Post-run artifact/reload validation. No training and no held-out execution."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import torch
from src.execution import select_controller
from src.rl.phase2.curriculum import CurriculumEnv
from src.rl.phase2.evaluation import load_bank,evaluate_policy
from src.rl.phase2.protocol import sha256,validate_protocol,AUTHORIZATION

torch.set_num_threads(1)
report=ROOT/'reports/rehabilitation_phase2'
evidence=report/'evidence'
protocol_path=report/'protocol_v1.json'
digest=(report/'protocol_v1.sha256').read_text().split()[0]
protocol=validate_protocol(protocol_path,digest,AUTHORIZATION)
campaign=ROOT/protocol['campaign_directory']
result=json.loads((campaign/'campaign_result.json').read_text())
ledger=json.loads((campaign/'budget_ledger.json').read_text())
assert result['actual_collected']==sum(r['actual_collected'] for r in ledger['runs'])==73728
assert not result['stage1_passed_all_seeds'] and not result['stage2_attempted']
assert all(r['actual_collected']==24576 and r['status']=='completed' for r in ledger['runs'])
checkpoint_records=[]
for path in sorted(campaign.rglob('*.zip')):
    manifest=json.loads(path.with_suffix('.manifest.json').read_text())
    assert sha256(path)==manifest['sha256']==manifest['model_hash']
    assert manifest['git_commit']==subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip()
    assert manifest['configuration_hash']==digest
    assert manifest['dependency_lock_sha256']==sha256(ROOT/'requirements.lock.txt')
    assert manifest['actual_training_timesteps']<=24576 and manifest['curriculum_stage']==1
    checkpoint_records.append({'path':path.relative_to(ROOT).as_posix(), 'sha256':manifest['sha256'],
        'training_seed':manifest['training_seed'],'actual_training_timesteps':manifest['actual_training_timesteps']})
assert len(checkpoint_records)==21
reloads=[]
for run in result['runs']:
    validation=load_bank(ROOT/'scenarios/phase2_v1',1,'validation')
    env=CurriculumEnv(1,fixed_scenario=validation[0])
    controller,metadata=select_controller(env,'ppo',model_path=ROOT/run['selected_checkpoint'],allow_fallback=False)
    output=campaign/f'reloaded_seed{run["training_seed"]}_validation.json'
    repeated=evaluate_policy(1,validation,'ppo',model=controller.model,checkpoint_hash=run['selected_sha256'],output=output)
    # Latency/wall time vary; every task/action/cost outcome must match exactly.
    original=json.loads((ROOT/run['directory']/f'validation_{run["selected_at_collected"]:06d}.json').read_text())
    ignore={'mean_inference_ms','episode_wall_seconds'}
    for a,b in zip(original['episodes'],repeated['episodes']):
        assert {k:v for k,v in a.items() if k not in ignore}=={k:v for k,v in b.items() if k not in ignore}
    debug=evaluate_policy(1,load_bank(ROOT/'scenarios/phase2_v1',1,'debugging'),'ppo',model=controller.model,
        checkpoint_hash=run['selected_sha256'],output=campaign/f'selected_seed{run["training_seed"]}_debugging.json')
    failures=[r for r in repeated['episodes'] if not r['success']]
    reloads.append({'training_seed':run['training_seed'],'exact_100_episode_outcomes_reproduced':True,
        'debugging':debug['aggregate'],'failed_validation_episodes':failures})
    env.close()
review=json.loads((evidence/'phase1_verification.json').read_text())
changed=[name for name,d in review['protected_phase1_files'].items() if sha256(ROOT/name)!=d]
assert not changed,changed
preserved=json.loads((ROOT/'artifacts/historical_v1/baseline_manifest.json').read_text())
historical=[name for name in preserved['files'] if name.startswith(('reports/','models/','results/'))]
assert all(sha256(ROOT/name)==preserved['files'][name]['sha256'] for name in historical)
assert sha256(ROOT/'artifacts/historical_v1/snapshot.zip')==preserved['snapshot_sha256']
payload={'protocol_sha256':digest,'training_total_verified':result['actual_collected'],
    'checkpoint_records':checkpoint_records,'reloads':reloads,'protected_phase1_files_checked':len(review['protected_phase1_files']),
    'changed_phase1_protected_files':changed,'historical_live_files_checked':len(historical),
    'snapshot_sha256':preserved['snapshot_sha256'],'historical_archive_hash_matches':True,
    'held_out_rollouts':0,'ppo_fallback_count':0}
with (evidence/'postrun_verification.json').open('x',encoding='utf-8') as stream:json.dump(payload,stream,indent=2)
with (evidence/'campaign_result.json').open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2)
with (evidence/'budget_ledger.json').open('x',encoding='utf-8') as stream:json.dump(ledger,stream,indent=2)
print(json.dumps({'verified_checkpoint_hashes':len(checkpoint_records),'reloaded_policies':3,
    'protected_phase1_hashes':len(review['protected_phase1_files']),'historical_hashes':len(historical),
    'debugging_success':{r['training_seed']:r['debugging']['success_rate'] for r in reloads}},indent=2))
