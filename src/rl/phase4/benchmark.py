import json,time,subprocess,csv
from pathlib import Path
import numpy as np
from ...scenarios import scenario_fingerprint
from ..combined.control import read,atomic,exclusive
from ..phase2.protocol import ROOT,sha256,source_hash
from ..phase2.evaluation import optimal_static_steps
from ..phase2d.banks import symmetry_key
from ..phase3b.study import blocked_keys
from .service import PlanningService,CONTROLLERS,OUT,RAW
from .bank import make_case,GROUPS

def emit(**v):print(json.dumps(v,allow_nan=False),flush=True)
def sources():
    return {p:source_hash(ROOT/p) for p in ['src/rl/phase4/planner.py','src/rl/phase4/bank.py','src/rl/phase4/service.py','src/rl/phase4/benchmark.py','src/rl/phase3b/state.py','src/env/transition.py','src/env/manufacturing_env.py']}
def prepare():
    OUT.mkdir(parents=True,exist_ok=True);RAW.mkdir(parents=True,exist_ok=True)
    cases=[];seen=blocked_keys()
    for role in ('train','development','evaluation'):
        entry=read(ROOT/'reports/phase3b/dataset.json')['roles'][role];seen.update(r['symmetry_key'] for r in read((ROOT/entry['file']).with_suffix('.scenarios.json')))
    from ..phase3b.study import scene as previous_scene
    for role,rows in read(ROOT/'reports/phase3b/protocol.json')['frozen_banks'].items():seen.update(symmetry_key(previous_scene(row['index'],role)) for row in rows)
    for i in range(84):
        group,scene=make_case(i);key=symmetry_key(scene);assert key not in seen;seen.add(key)
        cases.append({'index':i,'group':group,'seed':scene.seed,'sha256':scenario_fingerprint(scene),'symmetry_key':key,'budget':scene.max_steps})
    p={'version':'phase4_dev_v1','parent_commit':'800478c','scenarios':cases,'controllers':list(CONTROLLERS),'horizon':3,'particles':16,'candidates':125,
        'objectives':{'risk_neutral':0.,'risk_aware':5.,'common':'Expected cumulative negative external reward +0.2 terminal public-static remaining mission distance + risk_coefficient*Pr(any collision in3steps)'},
        'sampling':'Phase3B empirical age hazards held fixed for all conditions; one categorical birth and conditional removals.16 independent futures reused across125 candidates; identical particle seeds across risk objectives at same public seed/step.',
        'tie_breaking':'Within1e-9 minimal score choose lexicographically earliest sequence in UP/DOWN/LEFT/RIGHT/STAY order',
        'information':'All controllers partial observations; no hidden schedules/lifetimes/simulator RNG. Exogenous bank events immutable and policy independent.',
        'stress':'Primary matches Phase3B birth0.08/life2..4. Other groups labeled development stress; high-activity lifetime changes intentionally test frozen predictor misspecification.',
        'decision_value':{'primary_group':'primary','comparison':'risk-aware versus A* (best cheaper reliable reference); risk-neutral additionally reported paired',
            'improvement':'Success gain>=5percentage points with paired95%CI lower>0 OR mean collisions reduction>=0.1 with CI upper<0',
            'no_degradation':'Success no worse than2points, collisions no worse than0.1/mission, mean reward no worse than0.5, planner p95<=500ms',
            'complete_matched_benchmark_required':True,'uncertainty':'2000 paired scenario bootstrap replicates, fixed seed4401; separate condition summaries; no confirmatory final banks'},
        'caps':{'simulator_transitions':30000,'benchmark_wall_seconds':3600,'unique_missions':120},'sources':sources(),
        'predictor_sha256':sha256(ROOT/'reports/phase3b/frequency_baselines.json'),'no_training':True}
    exclusive(OUT/'protocol.json',p);exclusive(OUT/'protocol_digest.json',{'sha256':sha256(OUT/'protocol.json')});exclusive(OUT/'budget.json',{'status':'prepared','actual_transitions':0,'wall_seconds':0.,'completed':[]})
    emit(phase='frozen',cases=len(cases),worst_case_transitions=sum(r['budget'] for r in cases)*5)

def validate():
    p=read(OUT/'protocol.json');assert sha256(OUT/'protocol.json')==read(OUT/'protocol_digest.json')['sha256'] and p['sources']==sources()
    assert sha256(ROOT/'reports/phase3b/frequency_baselines.json')==p['predictor_sha256'];return p

def summarize_rows(rows):
    latencies=np.concatenate([r['latencies_ms'] for r in rows]) if rows else np.array([])
    return {'missions':len(rows),'success_rate':float(np.mean([r['success'] for r in rows])),'completion_rate':float(np.mean([r['completion'] for r in rows])),
        'pickups_mean':float(np.mean([r['pickups'] for r in rows])),'deliveries_mean':float(np.mean([r['deliveries'] for r in rows])),
        'mean_collisions':float(np.mean([r['collisions'] for r in rows])),'collision_rate':sum(r['collisions'] for r in rows)/max(1,sum(r['steps'] for r in rows)),
        'timeout_rate':float(np.mean([r['timeout'] for r in rows])),'external_reward':float(np.mean([r['reward'] for r in rows])),'mean_steps':float(np.mean([r['steps'] for r in rows])),
        'mean_waiting_actions':float(np.mean([r['waiting_actions'] for r in rows])),'path_efficiency_success_only':float(np.mean([r['path_efficiency_success_only'] for r in rows if r['success']])) if any(r['success'] for r in rows) else None,
        'latency_median_ms':float(np.median(latencies)) if len(latencies) else None,'latency_p95_ms':float(np.quantile(latencies,.95)) if len(latencies) else None,'latency_max_ms':float(latencies.max()) if len(latencies) else None,
        'planning_calls':sum(r['planning_calls'] for r in rows),'imagined_transitions':sum(r['imagined_transitions'] for r in rows),'environmental_prediction_calls':sum(r['environmental_prediction_calls'] for r in rows)}

def paired(rows,left,right,group=None):
    a={r['index']:r for r in rows if r['controller']==left and (group is None or r['group']==group)};b={r['index']:r for r in rows if r['controller']==right and (group is None or r['group']==group)}
    ids=sorted(a.keys()&b.keys());rng=np.random.default_rng(4401);result={'pairs':len(ids),'left':left,'right':right}
    for field in ('success','collisions','reward','steps'):
        delta=np.array([float(a[i][field])-float(b[i][field]) for i in ids]);boot=delta[rng.integers(len(delta),size=(2000,len(delta)))].mean(1)
        result[field]={'mean_difference':float(delta.mean()),'paired_bootstrap95':[float(v) for v in np.quantile(boot,[.025,.975])]}
    return result

def run():
    p=validate();budget=read(OUT/'budget.json');assert budget['status']=='prepared','No automatic benchmark repetition/resume'
    budget['status']='active';atomic(OUT/'budget.json',budget);started=time.perf_counter();deadline=started+3600;rows=[];service=PlanningService();streams={};complete=True
    for case in p['scenarios']:
        if budget['actual_transitions']+5*case['budget']>30000 or time.perf_counter()>=deadline:complete=False;break
        for controller in CONTROLLERS:
            if time.perf_counter()>=deadline:complete=False;break
            payload=service.run(case['index'],controller,deadline=deadline);result=payload['episode_result'];plans=payload['planning']['decisions'];trajectory=result['trajectory']
            signature={r['step']:tuple(tuple(v) for v in r['state_after']['dynamic_blocks']) for r in trajectory}
            key=case['index']
            if key in streams:
                assert all(streams[key][step]==value for step,value in signature.items() if step in streams[key]),'Controller-dependent event sequence'
            else:streams[key]=signature
            assert scenario_fingerprint(make_case(case['index'])[1])==case['sha256']
            shortest=optimal_static_steps(make_case(case['index'])[1],3);prob=[];observed=[]
            for record,plan in zip(trajectory,plans):
                if plan.get('collision_probability_first_action') is not None:prob.append(plan['collision_probability_first_action']);observed.append(int(record['collision']))
            row={'index':case['index'],'group':case['group'],'controller':controller,'scenario_seed':case['seed'],'success':result['success'],'completion':result['tasks_completed']/result['total_tasks'],
                'pickups':result['pickups'],'deliveries':result['tasks_completed'],'collisions':result['collisions'],'timeout':result['truncated'],'steps':result['steps'],'reward':result['reward'],
                'waiting_actions':sum(r['action']==4 for r in trajectory),'path_efficiency_success_only':shortest/result['steps'] if result['success'] else None,
                'latencies_ms':payload['action_latencies_ms'],'planning_calls':len(plans),'imagined_transitions':sum(q.get('imagined_transitions',155) for q in plans),
                'environmental_prediction_calls':sum(q.get('environmental_prediction_calls',0) for q in plans),
                'estimated_first_collision_probabilities':prob,'observed_first_collisions':observed,'fallback_occurred':result['controller']['fallback_occurred']}
            rows.append(row);budget['actual_transitions']+=result['steps'];budget['wall_seconds']=time.perf_counter()-started;budget['completed'].append({'index':case['index'],'controller':controller,'steps':result['steps']});atomic(OUT/'budget.json',budget)
            if case['index'] in (0,24,36,48,60,72):exclusive(RAW/f'example_{case["index"]}_{controller}.json',payload)
            with (RAW/'episodes.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row,allow_nan=False)+'\n')
            if result['termination_reason'].startswith('controller_error') and time.perf_counter()>=deadline:complete=False;break
        if not complete:break
        if (case['index']+1)%12==0:emit(phase='benchmark',cases=case['index']+1,transitions=budget['actual_transitions'],wall_seconds=round(budget['wall_seconds'],1))
    budget['status']='complete' if complete else 'budget_limited_incomplete';budget['wall_seconds']=time.perf_counter()-started;atomic(OUT/'budget.json',budget)
    matched={i for i in range(84) if all(any(r['index']==i and r['controller']==k for r in rows) for k in CONTROLLERS)}
    rows=[r for r in rows if r['index'] in matched]
    if not rows:
        exclusive(OUT/'metrics.json',{'complete':False,'decision_value_accepted':False,'summaries':{},'conditions':{},'resources':budget,'reason':'No complete matched scenario block before resource stop'});return
    summaries={controller:summarize_rows([r for r in rows if r['controller']==controller]) for controller in CONTROLLERS}
    conditions={g[0]:{controller:summarize_rows([r for r in rows if r['controller']==controller and r['group']==g[0]]) for controller in CONTROLLERS if any(r['controller']==controller and r['group']==g[0] for r in rows)} for g in GROUPS}
    comparisons={label:paired(rows,'risk_aware_mpc','astar',group) for label,group in [('primary','primary'),('all',None)]}
    neutral=paired(rows,'risk_aware_mpc','risk_neutral_mpc','primary');delta=comparisons['primary'];a=conditions['primary']['risk_aware_mpc'];b=conditions['primary']['astar']
    improvement=(delta['success']['mean_difference']>=.05 and delta['success']['paired_bootstrap95'][0]>0) or (delta['collisions']['mean_difference']<=-.1 and delta['collisions']['paired_bootstrap95'][1]<0)
    acceptable=a['success_rate']>=b['success_rate']-.02 and a['mean_collisions']<=b['mean_collisions']+.1 and a['external_reward']>=b['external_reward']-.5 and a['latency_p95_ms']<=500
    risks={}
    for controller in ('risk_neutral_mpc','risk_aware_mpc'):
        records=[r for r in rows if r['controller']==controller];q=np.concatenate([r['estimated_first_collision_probabilities'] for r in records]);actual=np.concatenate([r['observed_first_collisions'] for r in records])
        risks[controller]={'decisions':len(q),'mean_predicted_first_action_risk':float(q.mean()),'observed_first_action_collision_rate':float(actual.mean()),'brier':float(np.square(q-actual).mean()),'scope':'First-action probabilities versus actual executed first actions; horizon-any risk is not falsely scored against replanned future actions.'}
    metrics={'complete':complete,'summaries':summaries,'conditions':conditions,'paired_aware_vs_astar':comparisons,'paired_aware_vs_neutral_primary':neutral,
        'risk_calibration':risks,'decision_value_accepted':bool(complete and improvement and acceptable),'policy_independent_events_verified':True,
        'resources':budget,'recommendation':'Retain A* unless frozen decision-value criteria pass; no tuning or extra sweeps','no_training':True}
    exclusive(OUT/'metrics.json',metrics)
    fields=[k for k in rows[0] if k not in ('latencies_ms','estimated_first_collision_probabilities','observed_first_collisions')]
    with (OUT/'benchmark.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    emit(phase='complete',accepted=metrics['decision_value_accepted'],transitions=budget['actual_transitions'],wall_seconds=round(budget['wall_seconds'],1))
