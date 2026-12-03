"""Bounded read-only evidence adapter for the product frontend. No experiments."""
from functools import lru_cache
from statistics import mean
from fastapi import APIRouter
from ..rl.phase2.protocol import ROOT,sha256
from ..rl.combined.control import read
from ..rl.combined.application import CurriculumService

def load(name):return read(ROOT/'reports'/name)

@lru_cache(maxsize=1)
def evidence():
    planning=load('phase4/metrics.json');groups=[]
    for condition,table in [('all',planning['summaries']),*planning['conditions'].items()]:
        groups.append({'id':'planning_'+condition,'title':'MPC · '+condition.replace('_',' '),
            'scope':'Phase4 development bank; matched partial6x6 missions. Frozen hazards; stress conditions separate. No protected final evaluation.',
            'metrics':['success','collisions','latency','reward'],
            'rows':[{'method':k,'success':v['success_rate'],'collisions':v['mean_collisions'],'latency':v['latency_p95_ms'],
                     'reward':v['external_reward'],'missions':v['missions'],'status':'Supported reference' if k=='astar' else 'Diagnostic baseline' if k=='greedy' else 'Development reference' if k=='deterministic_mpc' else 'Decision-value FAIL'} for k,v in table.items()]})
    registry=load('rehabilitation_phase2d/EXPERIMENT_REGISTRY.json');nav=[]
    for arm in ('A','B'):
        runs=[r for r in registry['runs'] if r['arm']==arm]
        for family in ('id','cross'):
            nav.append({'method':'PPO '+('original MLP' if arm=='A' else '+23 features'),'split':family,
                        'success':mean(r['selected_families'][family]['success_rate'] for r in runs),'status':'FAIL'})
    cloned=load('rehabilitation_phase2e/metrics.json')
    for row in cloned['methods']:
        if row['method'] in ('behavior_cloning','expert_initialized_ppo'):
            nav.append({'method':row['method'],'split':row['family'],'success':row['mean_success'],'status':'FAIL'})
    dagger=load('rehabilitation_phase2f/part_a_metrics.json')
    for method in ('dagger','constrained_dagger','constrained_bc'):
        for family in ('id','cross'):
            rows=[r for r in dagger['per_seed'] if r['method']==method and r['family']==family]
            nav.append({'method':method,'split':family,'success':mean(r['success_rate'] for r in rows),'status':'PASS' if dagger['gates'][method] else 'FAIL'})
    for family,label in [('id','Horizontal acquisition'),('cross','Vertical transfer')]:
        groups.append({'id':'navigation_'+family,'title':'Stage3 · '+label,
            'scope':'Frozen100-case family; three-seed means. Different supervision, features and training budgets. Stage3 neural navigation remains unaccepted.',
            'metrics':['success'],'rows':[r for r in nav if r['split']==family]})
    old=load('rehabilitation_phase2f/part_b_metrics.json')
    for condition in ('evaluation','partial_evaluation'):
        rows=[{'method':r['kind']+' seed'+str(r['seed']),'position':r['metrics']['position_accuracy'],
               'latency':r['p95_inference_ms'],'status':'Engineering gates FAIL'} for r in old['per_seed'] if r['condition']==condition]
        groups.append({'id':'world_'+condition,'title':'Action-conditioned world model · '+condition.replace('_',' '),
            'scope':'Phase3A one-step contract; independent-head model. Full and partial observations are separate. Not accepted for planning.',
            'metrics':['position','latency'],'rows':rows})
    temporal=load('phase3b/metrics.json')
    rows=[{'method':name,'brier':row['events']['balanced_brier'],'status':'Statistical reference'} for name,row in temporal['baselines'].items()]
    rows +=[{'method':'Temporal GRU seed'+str(row['seed']),'brier':row['events']['balanced_brier'],'status':'Added-value FAIL'} for row in temporal['learned']]
    groups.append({'id':'temporal','title':'Temporal GRU vs statistical baselines','scope':'Phase3B matched partial-observation transitions. Balanced conditional birth/removal Brier, lower is better. Rule-derived mechanical validity is not learned predictive value.',
                   'metrics':['brier'],'rows':rows})
    for method,values in temporal['multistep'].items():
        groups.append({'id':'multistep_'+method,'title':'Open loop · '+method,
            'scope':'Phase3B40 frozen cases, no oracle feedback after initialization. Known mechanics plus forecast occupancy; horizons1/3/5/10.',
            'metrics':['position','brier','rewardError'],
            'rows':[{'method':'Horizon '+h,'horizon':int(h),'position':v['position'],'brier':v['occupancy_brier'],
                     'rewardError':v['reward_error'],'status':'Engineering reference; neural value unaccepted'} for h,v in values.items()]})
    final_path=ROOT/'reports/phase5/metrics.json'
    if final_path.is_file():
        final=read(final_path)
        for condition,table in [('independent_all',final['independent_summaries']),*final['conditions'].items()]:
            groups.append({'id':'final_'+condition,'title':'FINAL · '+condition.replace('_',' '),
                'scope':'Frozen Phase5 final evaluation, separate from historical development. '+final['scope'],
                'metrics':['success','collisions','latency','reward'],
                'protocol_sha256':final['protocol_sha256'],'evidence_sha256':sha256(final_path),
                'rows':[{'method':k,'success':v['success_rate'],'collisions':v['mean_collisions'],'latency':v['latency_p95_ms'],'reward':v['external_reward'],'missions':v['missions'],
                    'status':'Operational default' if k=='astar' else 'Accepted curriculum scope only' if k.startswith('ppo_seed') else 'Experimental; Phase4 value FAIL' if k=='risk_aware_mpc' else 'Development reference'} for k,v in table.items()]})
    return {'version':'product_evidence_v1','groups':groups,'planning_accepted':planning['decision_value_accepted'],
            'benchmark_sha256':sha256(ROOT/'reports/phase4/metrics.json'),
            'protocol_sha256':sha256(ROOT/'reports/phase4/protocol.json'),
            'recommendation':'A* operational default; deterministic MPC development reference; probabilistic MPC decision-value gate FAIL.',
            'limitations':['Manufacturing grid simulation; no physical robot or autonomous-driving validation.',
                'Stage3 neural navigation and neural world models are not accepted operational capabilities.',
                'Recorded development/final groups retain their declared scope. Finite particles, horizon3 and frozen hazard misspecification limit robustness claims.']}

def router():
    r=APIRouter(prefix='/product',tags=['Frontend evidence'])
    @r.get('/evidence')
    def get_evidence():return evidence()
    @r.get('/demo')
    def get_demo():
        from ..rl.phase5.demo import payload
        return payload()
    @r.get('/catalog')
    def catalog():
        service=CurriculumService();profiles=service.catalog();stages=sorted({p['stage'] for p in profiles})
        return {'profiles':[{k:p[k] for k in ('experiment','stage','training_seed','checkpoint_sha256','available','research_scope')} for p in profiles],
                'scenarios':{str(stage):[{'scenario_id':s.scenario_id,'seed':s.seed} for s in service.scenarios(stage)] for stage in stages},
                'scope':'Accepted Stage1/2 profiles on compatible frozen development scenarios only; no fallback.'}
    return r
