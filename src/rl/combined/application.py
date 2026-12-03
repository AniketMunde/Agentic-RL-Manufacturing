"""Accepted research policies through the same environment, loader and rollout runner."""
from dataclasses import replace
from pathlib import Path
from uuid import uuid4
from typing import Literal
from fastapi import APIRouter
from pydantic import BaseModel,ConfigDict,Field
from ...domain import jsonable
from ...execution import RolloutRunner,select_controller,ControllerUnavailableError
from ...recovery import RecoveryPolicy
from ..phase2.curriculum import CurriculumEnv,STAGES
from ..phase2.evaluation import load_bank
from ..phase2.protocol import ROOT,sha256
from .control import REPORT,read,exclusive

class CurriculumService:
    def __init__(self,registry_path=None,run_root=None):
        self.registry_path=Path(registry_path) if registry_path else REPORT/'EXPERIMENT_REGISTRY.json'
        self.run_root=Path(run_root) if run_root else ROOT/'runs/combined/application'
    def catalog(self):
        if not self.registry_path.is_file():return []
        registry=read(self.registry_path);decisions=registry.get('decisions',{});entries=[]
        for run in registry.get('runs',[]):
            if decisions.get(run['experiment'])!='PASS':continue
            if run['stage']==1 and decisions.get('phase2b')!='PASS':continue
            path=ROOT/run['selected_checkpoint']
            entries.append({'experiment':run['experiment'],'stage':run['stage'],'training_seed':run['training_seed'],
                'checkpoint_sha256':run['selected_sha256'],'checkpoint':run['selected_checkpoint'],
                'observation_schema':'manufacturing_observation_v2',
                'selected_validation_success':run['selected_validation']['success_rate'],
                'available':path.is_file(),'research_scope':STAGES[run['stage']].description,
                'production_default':False,'fallback_allowed':False})
        return entries
    def scenarios(self,stage):
        if stage not in STAGES:raise ValueError('Unknown curriculum stage')
        return load_bank(ROOT/'scenarios/phase2_v1',stage,'validation')
    def run(self,*,stage,training_seed,scenario_seed,controller='ppo',on_step=None,persist=True):
        if controller not in {'ppo','astar'}:raise ValueError('Unsupported controller')
        if stage not in STAGES or training_seed not in (101,202,303):raise ValueError('Unknown stage/training seed')
        candidates=[c for c in self.catalog() if c['stage']==stage and c['training_seed']==training_seed]
        if not candidates:raise ControllerUnavailableError('No accepted policy for requested curriculum stage/seed')
        # More than one accepted intervention must never be silently chosen.
        if len(candidates)!=1:raise ControllerUnavailableError('Ambiguous accepted experiment; explicit profile required')
        selected=candidates[0]
        scenarios=[s for s in self.scenarios(stage) if s.seed==scenario_seed]
        if len(scenarios)!=1:raise ValueError('Only frozen development-validation scenario seeds are supported')
        scenario=scenarios[0];path=ROOT/selected['checkpoint']
        if not path.is_file() or sha256(path)!=selected['checkpoint_sha256']:
            raise ControllerUnavailableError('Accepted checkpoint is missing or its SHA-256 changed')
        manifest=read(path.with_suffix('.manifest.json'))
        if manifest.get('training_seed')!=training_seed or manifest.get('experiment')!=selected['experiment']:
            raise ControllerUnavailableError('Accepted checkpoint provenance disagrees with registry')
        env=CurriculumEnv(stage,fixed_scenario=scenario)
        try:
            agent,metadata=select_controller(env,controller,model_path=path,allow_fallback=False)
            metadata=replace(metadata,configuration={**metadata.configuration,'curriculum_stage':stage,
                'accepted_experiment':selected['experiment'],'training_seed':training_seed,
                'checkpoint_sha256':selected['checkpoint_sha256'],'model_version':'combined_frozen_experiment_v1',
                'scope':'development-validation research replay','information':'public_v2_full',
                'fallback_allowed':False,'initial_carrying':stage==1})
            result=RolloutRunner(env,agent,metadata,RecoveryPolicy(STAGES[stage].execution_budget+1),
                on_step=on_step,stall_limit=8).run(scenario=scenario,max_steps=STAGES[stage].execution_budget)
        finally:env.close()
        payload={'episode_result':result.to_dict(),'policy':selected,'mode':'classical execution' if controller=='astar' else 'learned PPO execution',
                 'scenario':scenario.to_dict(),'training_performed':False}
        if persist:
            directory=self.run_root/uuid4().hex;directory.mkdir(parents=True,exist_ok=False)
            exclusive(directory/'result.json',payload)
        return payload

class CurriculumRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    stage:int=Field(ge=1,le=5)
    training_seed:Literal[101,202,303]=101
    scenario_seed:int=Field(ge=0)
    controller:Literal['ppo','astar']='ppo'

def curriculum_router(service=None):
    service=service or CurriculumService();router=APIRouter(prefix='/curriculum',tags=['Accepted research policies'])
    @router.get('/catalog')
    def catalog():
        return {'policies':service.catalog(),'training_enabled':False,'scope':'development-validation replay; no final tests'}
    @router.get('/scenarios/{stage}')
    def scenarios(stage:int):
        accepted={p['stage'] for p in service.catalog()}
        if stage not in accepted:raise ValueError('Stage has no accepted policy')
        return [{'scenario_id':s.scenario_id,'seed':s.seed} for s in service.scenarios(stage)]
    @router.post('/run')
    def run(request:CurriculumRequest):
        return service.run(**request.model_dump())
    return router
