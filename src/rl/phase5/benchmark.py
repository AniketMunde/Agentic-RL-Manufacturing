"""One-shot preregistered final evaluation. No fitting, tuning or automatic retry."""
import csv,hashlib,json,time
import numpy as np
from ...domain import Scenario,ControllerMetadata
from ...env import ManufacturingEnv
from ...execution import RolloutRunner,select_controller
from ...recovery import RecoveryPolicy
from ...scenarios import load_scenario,scenario_fingerprint
from ..phase2.protocol import ROOT,sha256,source_hash
from ..combined.control import read,exclusive,atomic
from ..combined.application import CurriculumService
from ..phase2.curriculum import CurriculumEnv,STAGES
from ..phase2.evaluation import optimal_static_steps,wilson
from ..phase4.service import factory,Measured
from ..phase4.benchmark import summarize_rows,paired
from .bank import GROUPS,candidate,geometry

OUT=ROOT/'reports/phase5';RAW=ROOT/'runs/phase5'
METHODS=('astar','greedy','deterministic_mpc','risk_aware_mpc')
CAP=30000;WALL=3600
def sources():
    paths=['src/rl/phase5/bank.py','src/rl/phase5/benchmark.py','src/rl/phase4/planner.py','src/rl/phase4/service.py','src/rl/phase3b/planning.py','src/rl/phase3b/state.py','src/env/manufacturing_env.py','src/env/transition.py','src/execution.py','src/rl/phase2/curriculum.py','src/rl/rule_based.py']
    return {p:source_hash(ROOT/p) for p in paths}

def historic_scenes():
    # Definitions only. This never runs a protected scenario or inspects outcomes.
    from ..phase3b.study import scene
    for row in read(ROOT/'scenarios/phase2_v1/manifest.json')['entries']:yield load_scenario(ROOT/'scenarios/phase2_v1'/row['path'])
    for row in read(ROOT/'scenarios/v2/manifest.json')['files']:yield load_scenario(ROOT/'scenarios/v2'/row['path'])
    for row in read(ROOT/'scenarios/phase2d_v1/manifest.json')['entries']:yield load_scenario(ROOT/row['path'])
    for path in (ROOT/'runs/phase2f').glob('world_*.scenarios.json'):
        for row in read(path):
            if 'scenario' in row:yield Scenario.from_dict(row['scenario'])
    for role,entry in read(ROOT/'reports/phase3b/dataset.json')['roles'].items():
        for row in read((ROOT/entry['file']).with_suffix('.scenarios.json')):yield Scenario.from_dict(row['scenario'])
    for role,rows in read(ROOT/'reports/phase3b/protocol.json')['frozen_banks'].items():
        for row in rows:yield scene(row['index'],role)
    from ..phase4.bank import make_case
    for i in range(84):yield make_case(i)[1]

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);RAW.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'protocol.json').exists(),'Protocol already frozen'
    old=list(historic_scenes());blocked={geometry(s) for s in old};seen=set(blocked);cases=[];index=0
    for group in GROUPS:
        accepted=0
        while accepted<12:
            s=candidate(index,group);index+=1;key=geometry(s)
            if key in seen:continue
            seen.add(key);accepted+=1;cases.append({'group':group,'scenario':s.to_dict(),'geometry_key':key,'sha256':scenario_fingerprint(s)})
    protected=[];manifest=read(ROOT/'scenarios/phase2_v1/manifest.json')
    assert manifest['executed_final_scenarios']==0
    for row in manifest['entries']:
        if row['stage'] in (1,2) and row['role'] in ('final_id','distribution_shift'):
            s=load_scenario(ROOT/'scenarios/phase2_v1'/row['path'])
            protected.append({'group':f"stage{row['stage']}_{row['role']}",'stage':row['stage'],'scenario':s.to_dict(),'sha256':scenario_fingerprint(s),'file':'scenarios/phase2_v1/'+row['path'],'file_sha256':sha256(ROOT/'scenarios/phase2_v1'/row['path'])})
    for row in read(ROOT/'scenarios/v2/manifest.json')['files']:
        if row['role']=='final_test':
            s=load_scenario(ROOT/'scenarios/v2'/row['path']);protected.append({'group':'protected_v2_full','stage':0,'scenario':s.to_dict(),'sha256':scenario_fingerprint(s),'file':'scenarios/v2/'+row['path'],'file_sha256':sha256(ROOT/'scenarios/v2'/row['path'])})
    profiles=CurriculumService().catalog();assert len(profiles)==6 and all(p['available'] for p in profiles)
    for p in profiles:assert sha256(ROOT/p['checkpoint'])==p['checkpoint_sha256']
    compatibility={'v2_full10x10':'A*/greedy compatible; MPC partial6x6 and accepted4x4 PPO incompatible.',
      'curriculum_final_id_stage1_2':'All6 accepted profiles evaluated separately with original initialization, horizon40 and execution budgets24/40. A*/greedy matched. Scenario role holdout does not imply D4-independent geometries.',
      'curriculum_shift_stage1_2':'Protected5x5: A*/greedy only; fixed4x4 PPO spaces incompatible. No resizing or adaptation.',
      'curriculum_stage3_5':'Preserved outside frozen final scope to respect the interaction cap; no accepted neural policies. A*/greedy could run but are not claimed incompatible.',
      'independent_partial6x6':'48 preregistered cases,12 per condition; exact configuration and D4 geometry/task exclusion against historical definitions. Events, budget, identity and seed ignored for stricter geometry exclusion.'}
    p={'version':'phase5_final_v1','parent_commit':'c6e9561','sources':sources(),'independent':cases,'protected':protected,'profiles':profiles,
       'compatibility':compatibility,'historical_geometry_count':len(blocked),'historical_geometry_sha256':hashlib.sha256('\n'.join(sorted(blocked)).encode()).hexdigest(),
       'controllers':list(METHODS),'horizon':3,'particles':16,'risk_coefficient':5.,'predictor':'frozen phase3b empirical age hazard',
       'predictor_sha256':sha256(ROOT/'reports/phase3b/frequency_baselines.json'),
       'metrics':'External success/completion, pickups/deliveries, collisions/timeouts, reward, steps, static path efficiency(success only), median/p95 measured act latency, imagined/prediction calls; paired scenario bootstrap2000 fixed seed4401, Wilson95 success intervals; per condition and PPO profile. No pooled independent-seed sample claim.',
       'selection':'A* remains default; Phase4 decision-value FAIL retained. Final evaluation describes frozen controllers; no new thresholds or tuning.',
       'resource_caps':{'transitions':CAP,'wall_seconds':WALL,'worst_case_transitions':29440},'no_training':True}
    exclusive(OUT/'protocol.json',p);exclusive(OUT/'protocol_digest.json',{'sha256':sha256(OUT/'protocol.json')})
    exclusive(OUT/'budget.json',{'status':'prepared','actual_transitions':0,'completed_runs':0,'wall_seconds':0.})
    print(json.dumps({'phase':'frozen','independent_cases':len(cases),'protected_cases':len(protected),'profiles':len(profiles),'worst_case':29440}))

def validate():
    p=read(OUT/'protocol.json');assert sha256(OUT/'protocol.json')==read(OUT/'protocol_digest.json')['sha256'] and p['sources']==sources()
    assert sha256(ROOT/'reports/phase3b/frequency_baselines.json')==p['predictor_sha256']
    for r in p['protected']:assert sha256(ROOT/r['file'])==r['file_sha256']
    for r in [*p['independent'],*p['protected']]:assert scenario_fingerprint(Scenario.from_dict(r['scenario']))==r['sha256']
    return p

class FinalCurriculumEnv(CurriculumEnv):
    """Explicit Phase5 authorization only; original development guard stays intact."""
    def reset(self,*,seed=None,options=None):
        s=(options or {}).get('scenario') or self.fixed
        if self.stage not in (1,2) or s.role.value!='final_test':raise ValueError('Only frozen Stage1/2 final scenarios')
        ManufacturingEnv.reset(self,options={'scenario':s});self.set_execution_budget(STAGES[self.stage].execution_budget)
        if self.stage==1:self.tasks[0].status='picked'
        return self._compute_observation(),self._info(curriculum_stage=self.stage,initial_carrying=self.stage==1)

def run():
    p=validate();b=read(OUT/'budget.json');assert b['status']=='prepared','Never repeat/resume final evaluation automatically'
    b['status']='active';atomic(OUT/'budget.json',b);started=time.perf_counter();deadline=started+WALL;rows=[];models={};rates=read(ROOT/'reports/phase3b/frequency_baselines.json')
    planned=[]
    for entry in p['independent']:planned.append((entry,[(k,None) for k in METHODS]))
    for entry in p['protected']:
        methods=[('astar',None),('greedy',None)]
        if entry['stage'] in (1,2) and entry['group'].endswith('final_id'):
            methods += [('ppo_seed'+str(profile['training_seed']),profile) for profile in p['profiles'] if profile['stage']==entry['stage']]
        planned.append((entry,methods))
    expected=sum(len(methods) for _,methods in planned);assert expected==560
    try:
        for case_index,(entry,methods) in enumerate(planned):
            s=Scenario.from_dict(entry['scenario']);stage=entry.get('stage',0);limit=STAGES[stage].execution_budget if stage else s.max_steps
            if b['actual_transitions']+limit*len(methods)>CAP or time.perf_counter()>=deadline:raise RuntimeError('Final evaluation resource stop')
            streams={}
            for name,profile in methods:
                if time.perf_counter()>=deadline:raise RuntimeError('Final evaluation wall stop')
                env=FinalCurriculumEnv(stage,fixed_scenario=s) if stage else ManufacturingEnv(scenario=s)
                if profile:
                    key=(stage,name)
                    if key not in models:models[key]=select_controller(env,'ppo',model_path=ROOT/profile['checkpoint'],allow_fallback=False)
                    agent,metadata=models[key]
                else:
                    agent=factory(name,s.seed,rates,deadline);metadata=ControllerMetadata(name,name,env.schema_version,{'scope':'Phase5 frozen final','fallback_allowed':False,'protocol_sha256':sha256(OUT/'protocol.json')})
                measured=Measured(agent)
                def charge(record):
                    b['actual_transitions']+=1
                    assert b['actual_transitions']<=CAP
                try:r=RolloutRunner(env,measured,metadata,RecoveryPolicy(limit+1),stall_limit=8,on_step=charge).run(scenario=s,max_steps=limit)
                finally:env.close()
                assert not r.controller.fallback_occurred and not r.termination_reason.startswith('controller_error'),r.termination_reason
                for record in r.trajectory:
                    signature=tuple(record.state_after.dynamic_blocks)
                    if record.step in streams:assert streams[record.step]==signature,'Controller-dependent exogenous events'
                    else:streams[record.step]=signature
                plans=getattr(agent,'plans',[]);calls=getattr(agent,'calls',0)
                row={'index':case_index,'group':entry['group'],'controller':name,'seed':s.seed,'success':r.success,'completion':r.tasks_completed/r.total_tasks,'pickups':r.pickups,'deliveries':r.tasks_completed,'collisions':r.collisions,'timeout':r.truncated,'steps':r.steps,'reward':r.reward,
                     'waiting_actions':sum(int(t.action)==4 for t in r.trajectory),'path_efficiency_success_only':optimal_static_steps(s,stage or 3)/r.steps if r.success else None,
                     'latencies_ms':measured.latencies,'planning_calls':len(plans),'imagined_transitions':calls+3*len(plans) if name=='deterministic_mpc' else calls,
                     'environmental_prediction_calls':48*len(plans) if name=='risk_aware_mpc' else 0,'fallback_occurred':False}
                rows.append(row)
                with (RAW/'episodes.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row,allow_nan=False)+'\n')
                b.update(completed_runs=len(rows),wall_seconds=time.perf_counter()-started);atomic(OUT/'budget.json',b)
        b['status']='complete'
    except Exception as error:
        b.update(status='failed_or_incomplete_preserved',error=type(error).__name__+': '+str(error))
        if 'r' in locals():exclusive(RAW/'failed_episode.json',r.to_dict())
        raise
    finally:b['wall_seconds']=time.perf_counter()-started;atomic(OUT/'budget.json',b)
    groups={}
    for group in dict.fromkeys(r['group'] for r in rows):
        table={}
        for name in dict.fromkeys(r['controller'] for r in rows if r['group']==group):
            records=[r for r in rows if r['group']==group and r['controller']==name];v=summarize_rows(records);v['success_wilson95']=wilson(sum(r['success'] for r in records),len(records));table[name]=v
        groups[group]=table
    main=[r for r in rows if r['controller'] in METHODS and r['group'] in GROUPS]
    summaries={name:summarize_rows([r for r in main if r['controller']==name]) for name in METHODS}
    comparisons={g:{name:paired(rows,name,'astar',g) for name in groups[g] if name!='astar'} for g in groups}
    result={'version':'phase5_final_v1','complete':True,'independent_summaries':summaries,'conditions':groups,'paired_vs_astar':comparisons,'resources':b,
      'scope':'Independent partial6x6 versus separate protected full-information banks. PPO profiles are paired within stage, not pooled as independent scenarios.',
      'recommendation':'Retain A*. Phase4 probabilistic decision-value gate remains FAIL. No final-result tuning or population equivalence claim.',
      'policy_independent_events_verified':True,'protocol_sha256':sha256(OUT/'protocol.json')}
    exclusive(OUT/'metrics.json',result)
    fields=[k for k in rows[0] if k!='latencies_ms']
    with (OUT/'benchmark.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    print(json.dumps({'phase':'complete','runs':len(rows),'transitions':b['actual_transitions'],'wall_seconds':round(b['wall_seconds'],2),'independent':{k:round(v['success_rate'],3) for k,v in summaries.items()}}))
