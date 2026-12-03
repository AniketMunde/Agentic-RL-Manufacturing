"""Persistent, conservative authorization accounting for the combined campaign."""
import json
import os
from pathlib import Path
from uuid import uuid4
from ..phase2.protocol import ROOT, sha256, source_hash

REPORT = ROOT/'reports/rehabilitation_phase2_combined'
CAPS = {'shaping':73728, 'entropy':73728, 'stage2':150000,
        'stage3':300000, 'stage4':450000, 'stage5':600000}
PER_SEED = {'shaping':24576, 'entropy':24576, 'stage2':49664,
            'stage3':99840, 'stage4':149504, 'stage5':199680}

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def atomic(path, data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    with temp.open('w',encoding='utf-8',newline='\n') as handle:
        json.dump(data,handle,indent=2,allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temp.replace(path)

def exclusive(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='\n') as handle:
        json.dump(data,handle,indent=2,allow_nan=False);handle.write('\n')

def validate(path, digest):
    if sha256(path)!=digest:raise PermissionError('Protocol hash mismatch')
    p=read(path)
    if p['experiment'] not in CAPS or p['training_seeds']!=[101,202,303]:
        raise PermissionError('Unauthorized experiment or seeds')
    if p['per_seed_transitions']!=PER_SEED[p['experiment']]:
        raise PermissionError('Unauthorized allocation')
    if p['ppo']['n_envs']!=4 or p['ppo']['n_steps']!=128:
        raise PermissionError('Rollout granularity changed')
    if sha256(ROOT/p['bank_manifest'])!=p['bank_manifest_sha256']:
        raise PermissionError('Bank changed')
    entries=[e for e in read(ROOT/p['bank_manifest'])['entries']
             if e['stage']==p['stage'] and e['role']=='validation']
    if entries!=p['validation_entries']:raise PermissionError('Manifest/protocol disagreement')
    for name,value in p['source_hashes'].items():
        if source_hash(ROOT/name)!=value:raise PermissionError('Source changed: '+name)
    return p

class Program:
    """Caller holds an exclusive process lock for every mutation and all training."""
    def __init__(self,root=REPORT):self.root=Path(root)
    def reserve(self, experiment, seed, digest, directory):
        ledger=read(self.root/'RESOURCE_BUDGET_LEDGER.json')
        registry=read(self.root/'EXPERIMENT_REGISTRY.json')
        runs=ledger['runs']
        if experiment not in CAPS or seed not in (101,202,303):raise PermissionError('Unknown allocation')
        if any(r['experiment']==experiment and r['seed']==seed for r in runs):
            raise PermissionError('Run already reserved: reconcile it; never silently restart')
        if any(r['status']!='completed' for r in runs):raise PermissionError('Unresolved prior run')
        if experiment=='entropy':
            if not registry.get('decisions',{}).get('shaping')=='FAIL':raise PermissionError('Shaping gate not failed')
        if experiment.startswith('stage'):
            stage=int(experiment[-1]); prior='phase2b' if stage==2 else 'stage'+str(stage-1)
            if registry.get('decisions',{}).get(prior)!='PASS':raise PermissionError('Predecessor gate not accepted')
        reserve=PER_SEED[experiment]
        charged=sum(r['actual_collected'] if r['status']=='completed' else r['reserved'] for r in runs)
        if charged+reserve>ledger['maximum_new_collected']:raise PermissionError('Program cap')
        if sum(r['reserved'] for r in runs if r['experiment']==experiment)+reserve>CAPS[experiment]:
            raise PermissionError('Experiment cap')
        if ledger['actual_training_wall_seconds']>=ledger['maximum_training_wall_seconds']:
            raise PermissionError('Training wall cap')
        row={'run_id':uuid4().hex,'experiment':experiment,'seed':seed,'reserved':reserve,
             'actual_collected':0,'training_wall_seconds':0.,'status':'active',
             'protocol_sha256':digest,'directory':directory}
        runs.append(row);atomic(self.root/'RESOURCE_BUDGET_LEDGER.json',ledger)
        self.state(active_experiment=row,stage=experiment)
        return row
    def state(self,**changes):
        path=self.root/'EXECUTION_STATE.json';state=read(path);state.update(changes);atomic(path,state)
    def progress(self,run_id,collected,seconds,status='active'):
        path=self.root/'RESOURCE_BUDGET_LEDGER.json';ledger=read(path)
        row=next(r for r in ledger['runs'] if r['run_id']==run_id)
        if row['status']=='completed' or collected<row['actual_collected'] or collected>row['reserved']:
            raise PermissionError('Invalid progress or cap exceeded')
        row.update(actual_collected=collected,training_wall_seconds=seconds,status=status)
        ledger['actual_new_collected']=sum(r['actual_collected'] for r in ledger['runs'])
        ledger['actual_training_wall_seconds']=sum(r['training_wall_seconds'] for r in ledger['runs'])
        atomic(path,ledger)
        self.state(new_collected_transitions=ledger['actual_new_collected'],
                   remaining_authorized_new_transitions=ledger['maximum_new_collected']-ledger['actual_new_collected'],
                   new_training_wall_seconds=ledger['actual_training_wall_seconds'],
                   active_experiment=None if status=='completed' else row)
    def finish(self,row,result):
        self.progress(row['run_id'],result['actual_collected'],result['training_wall_seconds'],'completed')
        path=self.root/'EXPERIMENT_REGISTRY.json';registry=read(path)
        registry.setdefault('runs',[]).append(result);atomic(path,registry)
    def decision(self,experiment,passed):
        path=self.root/'EXPERIMENT_REGISTRY.json';registry=read(path)
        registry.setdefault('decisions',{})[experiment]='PASS' if passed else 'FAIL';atomic(path,registry)

def check_preservation():
    data=read(REPORT/'evidence/protected_manifest.json')
    # The inventory is a list with exact-byte digests, not portable source hashes.
    entries=data.get('files',data)
    if isinstance(entries,dict):entries=[{'path':k,'sha256':v} for k,v in entries.items()]
    for item in entries:
        if sha256(ROOT/item['path'])!=item['sha256']:raise PermissionError('Protected artifact changed: '+item['path'])
    return len(entries)
