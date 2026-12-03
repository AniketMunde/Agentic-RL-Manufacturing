import time
from pathlib import Path
from uuid import uuid4
from fastapi import APIRouter
from pydantic import BaseModel,ConfigDict,Field
from typing import Literal
from ...domain import ControllerMetadata
from ...env import ManufacturingEnv
from ...execution import RolloutRunner
from ...recovery import RecoveryPolicy
from ...rl.rule_based import RuleBasedAgent
from ..phase2.evaluation import TrivialController
from ..phase2.protocol import ROOT,sha256
from ..combined.control import read,exclusive
from ..phase3b.planning import PredictivePlanner
from .planner import ParticlePlanner,RISK_COEFFICIENT
from .bank import make_case,GROUPS

OUT=ROOT/'reports/phase4';RAW=ROOT/'runs/phase4'
CONTROLLERS=('astar','greedy','deterministic_mpc','risk_neutral_mpc','risk_aware_mpc')

class Measured:
    def __init__(self,agent):self.agent=agent;self.latencies=[]
    def reset(self):self.agent.reset()
    def act(self,obs):
        started=time.perf_counter();action=self.agent.act(obs);self.latencies.append((time.perf_counter()-started)*1000);return action
    @property
    def last_path_result(self):return getattr(self.agent,'last_path_result',None)

def factory(name,seed,rates,deadline=float('inf')):
    if name=='astar':return RuleBasedAgent()
    if name=='greedy':return TrivialController('greedy',seed)
    if name=='deterministic_mpc':return PredictivePlanner(rates)
    if name in ('risk_neutral_mpc','risk_aware_mpc'):return ParticlePlanner(rates,seed,0. if name=='risk_neutral_mpc' else RISK_COEFFICIENT,deadline)
    raise ValueError('Unsupported planning controller')

class PlanningService:
    def catalog(self):
        return [{'index':i,'group':make_case(i)[0],'scenario_id':make_case(i)[1].scenario_id,'budget':make_case(i)[1].max_steps} for i in range(sum(g[1] for g in GROUPS))]
    def run(self,scenario_index,controller,persist=False,deadline=float('inf')):
        if isinstance(scenario_index,bool) or not isinstance(scenario_index,int):raise ValueError('Scenario index must be an integer')
        group,scene=make_case(scenario_index);rates=read(ROOT/'reports/phase3b/frequency_baselines.json');agent=factory(controller,scene.seed,rates,deadline)
        if (OUT/'protocol.json').exists():
            from ...scenarios import scenario_fingerprint
            protocol=read(OUT/'protocol.json');expected=protocol['scenarios'][scenario_index]
            if expected['sha256']!=scenario_fingerprint(scene):raise ValueError('Frozen Phase4 scenario changed')
        env=ManufacturingEnv(scenario=scene)
        metadata=ControllerMetadata(controller,controller,env.schema_version,{'information':'partial public observations','fallback_allowed':False,
            'protocol_sha256':sha256(OUT/'protocol.json') if (OUT/'protocol.json').exists() else None,'predictor':'phase3b_empirical_age_hazard' if 'risk_' in controller else 'public rules' if 'mpc' in controller else 'classical',
            'predictor_sha256':sha256(ROOT/'reports/phase3b/frequency_baselines.json'),'scope':'versioned development benchmark; no protected evaluation'})
        measured=Measured(agent);start=time.perf_counter()
        try:result=RolloutRunner(env,measured,metadata,RecoveryPolicy(scene.max_steps+1),stall_limit=8).run(scenario=scene,max_steps=scene.max_steps)
        finally:env.close()
        plans=getattr(agent,'plans',[]);bounded=[]
        for p in plans[:scene.max_steps]:
            if 'selected_action' not in p:continue
            if controller=='deterministic_mpc':
                p={**p,'objective':-p['score'],'expected_external_and_terminal_cost':-p['score'],'collision_probability_horizon':None,'collision_probability_first_action':None,
                    'particle_count':1,'imagined_transitions':155,'environmental_prediction_calls':0,'predictor':'public_partial_occupancy_persistence',
                    'predicted_modal_path':p['predicted_path'],'candidates':[{'sequence':r['sequence'],'objective':-r['score']} for r in p['top_candidates']]}
            bounded.append(p)
        payload={'episode_result':result.to_dict(),'scenario':scene.to_dict(),'group':group,'planning':{'requested_controller':controller,'effective_controller':result.controller.effective_controller,
            'fallback_occurred':result.controller.fallback_occurred,'predictor_identity':metadata.configuration['predictor'],'decisions':bounded,'decision_count':len(plans)},
            'action_latencies_ms':measured.latencies,'measured_execution_ms':(time.perf_counter()-start)*1000,'training_performed':False,'mode':'canonical mission execution followed by recorded replay'}
        if persist:
            directory=RAW/'application'/uuid4().hex;directory.mkdir(parents=True,exist_ok=False);exclusive(directory/'result.json',payload)
        return payload

class PlanningRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    scenario_index:int=Field(ge=0,lt=84)
    controller:Literal['astar','greedy','deterministic_mpc','risk_neutral_mpc','risk_aware_mpc']='astar'

def router(service=None):
    service=service or PlanningService();r=APIRouter(prefix='/planning',tags=['Public predictive planning'])
    @r.get('/catalog')
    def catalog():return {'scenarios':service.catalog(),'controllers':list(CONTROLLERS),'training_enabled':False,'scope':'Phase4 development only'}
    @r.post('/run')
    def run(request:PlanningRequest):return service.run(**request.model_dump())
    return r
