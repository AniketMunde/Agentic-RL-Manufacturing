"""One canonical demonstration recording, reused by all UI/release checks."""
import json,time
from ...domain import Scenario,Task,DynamicEvent,ScenarioRole,ControllerMetadata
from ...env import ManufacturingEnv
from ...execution import RolloutRunner
from ...recovery import RecoveryPolicy
from ..rule_based import RuleBasedAgent
from ..combined.control import read,exclusive
from .benchmark import OUT,RAW,ROOT

def scenario():
    walls=tuple((r,c) for c in (4,8,12) for r in range(3,13) if r not in (6,10))
    legs=[((2,2),(13,13)),((13,2),(2,13)),((2,6),(13,10)),((13,6),(2,10))]
    tasks=tuple(Task('transport'+str(i+1),'Material '+str(i+1),a,b,(3,3,2,1)[i]) for i,(a,b) in enumerate(legs))
    events=tuple(DynamicEvent(t,p,life) for t,p,life in [(8,(2,7),4),(34,(6,8),5),(75,(10,12),4),(120,(2,10),4)])
    return Scenario('industrial-demo-16x16-v1',(16,16),(1,1),walls,tasks,250,25590001,events,'partial',ScenarioRole.DEVELOPMENT,operating_mode='explicit')

def record():
    OUT.mkdir(parents=True,exist_ok=True);RAW.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'demo.json').exists() and not (OUT/'demo_budget.json').exists(),'Demonstration cannot be silently repeated'
    exclusive(OUT/'demo_budget.json',{'status':'active','reserved_missions':1,'max_transitions':250,'authorized_max_missions':3,'authorized_max_transitions':1000})
    s=scenario();env=ManufacturingEnv(scenario=s);started=time.perf_counter();count=0
    def charge(r):
        nonlocal count
        count+=1
    try:r=RolloutRunner(env,RuleBasedAgent(),ControllerMetadata('astar','astar',env.schema_version,{'scope':'Illustrative16x16 canonical demonstration; no scalability or physical validation','fallback_allowed':False}),RecoveryPolicy(251),on_step=charge).run(scenario=s,max_steps=250)
    finally:env.close()
    payload={'episode_result':r.to_dict(),'scenario':s.to_dict(),'mode':'Saved canonical industrial demonstration; loading this record performs no new simulator execution','training_performed':False,'scope':'Illustrative only, separate from scientific banks'}
    with (OUT/'demo.json').open('x',encoding='utf-8') as stream:json.dump(payload,stream,separators=(',',':'),allow_nan=False)
    from ..combined.control import atomic
    atomic(OUT/'demo_budget.json',{'status':'complete','missions':1,'actual_transitions':count,'wall_seconds':time.perf_counter()-started,'authorized_max_missions':3,'authorized_max_transitions':1000,'application_requests_reuse_this_record':True})
    assert count<=250 and r.controller.effective_controller=='astar'
    print(json.dumps({'demo':'recorded','grid':16,'tasks_completed':r.tasks_completed,'success':r.success,'steps':count}))

def payload():
    path=OUT/'demo.json'
    if not path.is_file():raise ValueError('Demonstration recording unavailable; prepare it explicitly with experiments/run_phase5.py demo')
    return read(path)
