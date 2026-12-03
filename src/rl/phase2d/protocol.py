"""Separate Phase 2D authorization, preservation, sequential gates and accounting."""
from pathlib import Path
from uuid import uuid4
from ..phase2.protocol import ROOT,sha256,source_hash
from ..combined.control import read,atomic,exclusive

REPORT=ROOT/'reports/rehabilitation_phase2d'
PER_SEED={'A':99840,'B':99840,'C':99840,'D':99840,'stage4':199680,'stage5':299520}
MAXIMUM=2695680

def preservation():
    entries=read(REPORT/'evidence/preservation_manifest.json')
    for name,digest in entries.items():
        if sha256(ROOT/name)!=digest:raise PermissionError('Protected evidence mismatch: '+name)
    return len(entries)

def validate(path,digest):
    if sha256(path)!=digest:raise PermissionError('Frozen Phase2D protocol mismatch')
    p=read(path)
    if p['training_seeds']!=[101,202,303] or p['maximum_new_collected']!=MAXIMUM:raise PermissionError('Unauthorized limits')
    if p['maximum_learning_wall_seconds']!=43200 or p['ppo']['n_envs']!=4 or p['ppo']['n_steps']!=128:
        raise PermissionError('Unauthorized runtime/rollout configuration')
    for name,value in p['source_hashes'].items():
        if source_hash(ROOT/name)!=value:raise PermissionError('Frozen training source changed: '+name)
    if sha256(ROOT/p['bank_manifest'])!=p['bank_manifest_sha256']:raise PermissionError('Bank manifest changed')
    support=read(ROOT/p['bank_manifest'])['training_distribution']
    if sha256(ROOT/support['support_artifact'])!=support['support_sha256']:raise PermissionError('Training-support audit changed')
    from .banks import load_family
    for family in ('id','cross','debug'):
        actual=load_family(family)
        if [s.seed for s in actual]!=p['scenario_seeds'][family]:raise PermissionError('Scenario membership differs')
    preservation();return p

def selection_key(evaluations,collected):
    values=[evaluation['aggregate'] for evaluation in evaluations.values()]
    return (min(a['success_rate'] for a in values),sum(a['success_rate'] for a in values)/len(values),
        sum(a['completion_rate'] for a in values)/len(values),-sum(a['mean_collisions'] for a in values),
        -sum(a['mean_steps_all'] for a in values),-collected)

def passes(evaluations,stage=3):
    threshold={3:.90,4:.85,5:.80}[stage];collision={3:.5,4:1.,5:2.}[stage];per_action={3:.02,4:.05,5:.05}[stage]
    return all(a['success_rate']>=threshold and a['mean_collisions']<=collision and
        a['collision_rate_per_action']<=per_action and a['timeout_rate']<=1-threshold+1e-9 and a['fallback_count']==0
        for a in (row['aggregate'] for row in evaluations.values()))

class Journal:
    """Mutation occurs under the exclusive training lock; completed IDs are immutable."""
    def __init__(self,root=REPORT):self.root=Path(root)
    def state(self,**changes):
        path=self.root/'EXECUTION_STATE.json';state=read(path);state.update(changes);atomic(path,state)
    def reserve(self,arm,seed,digest,directory):
        ledger=read(self.root/'RESOURCE_BUDGET_LEDGER.json');registry=read(self.root/'EXPERIMENT_REGISTRY.json')
        if arm not in PER_SEED or seed not in (101,202,303):raise PermissionError('Unauthorized arm/seed')
        if any(r['arm']==arm and r['seed']==seed for r in ledger['runs']):raise PermissionError('Duplicate run; reconcile, do not restart')
        if any(r['status']!='completed' for r in ledger['runs']):raise PermissionError('Unresolved prior run blocks training')
        decisions=registry['decisions']
        if arm in 'BCD':
            previous='ABCD'[:'ABCD'.index(arm)]
            if any(decisions.get(name)!='FAIL' for name in previous):raise PermissionError('Previous arms have not all failed')
        if arm=='stage4' and not registry.get('accepted_stage3_arm'):raise PermissionError('Stage3 not accepted')
        if arm=='stage5' and decisions.get('stage4')!='PASS':raise PermissionError('Stage4 not accepted')
        charged=sum(r['actual_collected'] if r['status']=='completed' else r['reserved'] for r in ledger['runs'])
        maximum=PER_SEED[arm]
        if charged+maximum>MAXIMUM or sum(r['reserved'] for r in ledger['runs'] if r['arm']==arm)+maximum>maximum*3:
            raise PermissionError('Interaction allocation exceeded')
        if ledger['learning_wall_seconds']>=43200:raise PermissionError('Learning wall cap')
        row={'run_id':uuid4().hex,'arm':arm,'seed':seed,'reserved':maximum,'actual_collected':0,
             'learning_wall_seconds':0.,'learning_cpu_seconds':0.,'evaluation_transitions':0,
             'directory':directory,'protocol_sha256':digest,'status':'active'}
        ledger['runs'].append(row);atomic(self.root/'RESOURCE_BUDGET_LEDGER.json',ledger)
        self.state(stage=arm,active_run=row,next_action='Continue reserved run; never restart it silently')
        return row
    def progress(self,run_id,collected,wall,cpu,evaluation,status='active'):
        path=self.root/'RESOURCE_BUDGET_LEDGER.json';ledger=read(path);row=next(r for r in ledger['runs'] if r['run_id']==run_id)
        if row['status']=='completed' or not row['actual_collected']<=collected<=row['reserved']:raise PermissionError('Invalid collection count')
        row.update(actual_collected=collected,learning_wall_seconds=wall,learning_cpu_seconds=cpu,evaluation_transitions=evaluation,status=status)
        for field in ('actual_collected','learning_wall_seconds','learning_cpu_seconds','evaluation_transitions'):
            ledger[field]=sum(r[field] for r in ledger['runs'])
        atomic(path,ledger);self.state(new_collected=ledger['actual_collected'],remaining_new_budget=MAXIMUM-ledger['actual_collected'],
            active_run=None if status=='completed' else row,learning_wall_seconds=ledger['learning_wall_seconds'])
    def finish(self,row,result):
        self.progress(row['run_id'],result['actual_collected'],result['learning_wall_seconds'],result['learning_cpu_seconds'],result['evaluation_transitions'],'completed')
        path=self.root/'EXPERIMENT_REGISTRY.json';data=read(path);data['runs'].append(result);atomic(path,data)
