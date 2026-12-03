"""Validated HTTP adapters to request-isolated canonical execution."""
from __future__ import annotations
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator
from ..domain import ControllerMetadata, EnvironmentState, RecoveryDecision, StepRecord, TaskPlan
from ..execution import ControllerUnavailableError
from ..service import ExecutionService

DEFAULT_COMMAND = 'Move item A from Storage A to Assembly B'


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    command: str = Field(min_length=1,max_length=1000)


class RunRequest(PlanRequest):
    controller: Literal['astar','ppo'] = 'astar'
    use_rl: bool | None = None
    seed: int = Field(default=0,ge=0,le=2**31-1)
    max_steps: int = Field(default=200,ge=1,le=5000)
    allow_fallback: bool = False

    @model_validator(mode='after')
    def resolve_legacy_flag(self):
        if self.use_rl is not None:
            wanted = 'ppo' if self.use_rl else 'astar'
            if 'controller' in self.model_fields_set and self.controller != wanted:
                raise ValueError('controller and use_rl disagree')
            self.controller = wanted
        return self


class ExplicitScenarioRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    scenario: dict
    controller: Literal['astar','ppo'] = 'astar'
    allow_fallback: bool = False


class EvaluateRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    command: str = Field(default=DEFAULT_COMMAND,min_length=1,max_length=1000)
    episodes: int = Field(default=8,ge=1,le=100)
    controllers: list[Literal['astar','ppo']] = Field(default_factory=lambda:['astar'],min_length=1,max_length=2)
    use_rl: bool | None = None
    seed: int = Field(default=100,ge=0,le=2**31-101)
    max_steps: int = Field(default=200,ge=1,le=5000)
    allow_fallback: bool = False

    @model_validator(mode='after')
    def resolve_legacy_flag(self):
        if self.use_rl is not None:
            wanted = ['ppo' if self.use_rl else 'astar']
            if 'controllers' in self.model_fields_set and self.controllers != wanted:
                raise ValueError('controllers and use_rl disagree')
            self.controllers = wanted
        if len(set(self.controllers)) != len(self.controllers):
            raise ValueError('Controllers must be unique')
        return self


class PlanResponse(BaseModel):
    plan: TaskPlan


class MetricsResponse(BaseModel):
    success_rate: float
    avg_reward: float
    avg_steps: float
    avg_collisions: float
    task_completion_rate: float


class EpisodeResponse(BaseModel):
    scenario_id: str
    mission_id: str
    role: str
    seed: int
    reward: float
    steps: int
    collisions: int
    pickups: int
    tasks_completed: int
    total_tasks: int
    success: bool
    terminated: bool
    truncated: bool
    termination_reason: str
    controller: ControllerMetadata
    controller_changes: list[dict]
    reward_components: dict[str,float]
    recovery_decisions: list[RecoveryDecision]
    trajectory: list[StepRecord]
    final_state: EnvironmentState
    reward_version: str
    action_version: str
    event_semantics: str


class RunResponse(BaseModel):
    plan: TaskPlan
    episode_result: EpisodeResponse
    metrics: MetricsResponse


class ControllerEvaluationResponse(BaseModel):
    requested_controller: str
    effective_controllers: list[str]
    metrics: MetricsResponse
    results: list[EpisodeResponse]


class EvaluateResponse(BaseModel):
    scenario_ids: list[str]
    scenario_fingerprints: list[str]
    event_semantics: str
    comparisons: dict[str,ControllerEvaluationResponse]
    episodes: int
    agent_type: str


def create_app(service: ExecutionService | None=None, *, curriculum_service=None):
    service = service or ExecutionService()
    app = FastAPI(title='Manufacturing research API',version='2.0.0')
    app.state.execution_service = service

    @app.exception_handler(ControllerUnavailableError)
    async def controller_error(request, exc):
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=409,content={'detail':str(exc),'fallback_occurred':False})

    @app.exception_handler(ValueError)
    async def invalid_domain(request, exc):
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=422,content={'detail':str(exc)})

    @app.get('/health')
    def health():
        return {'status':'ok','observation_schema':'manufacturing_observation_v2',
                'training_enabled':False,'historical_checkpoint_compatible':False}

    @app.post('/plan',response_model=PlanResponse)
    def plan(req:PlanRequest):
        return {'plan':service.plan(req.command)}

    @app.post('/run_episode',response_model=RunResponse)
    def run_episode(req:RunRequest):
        return service.run_command(req.command,controller=req.controller,seed=req.seed,
            max_steps=req.max_steps,allow_fallback=req.allow_fallback)

    @app.post('/evaluate',response_model=EvaluateResponse)
    def evaluate(req:EvaluateRequest):
        scenarios = [service.scenario_for_command(req.command,seed=req.seed+i,max_steps=req.max_steps)[1]
                     for i in range(req.episodes)]
        result = service.evaluate(scenarios,controllers=req.controllers,allow_fallback=req.allow_fallback)
        effective = {name for comparison in result['comparisons'].values() for name in comparison['effective_controllers']}
        return {**result,'episodes':len(scenarios),'agent_type':next(iter(effective)) if len(effective)==1 else 'mixed'}
    from ..rl.combined.application import curriculum_router
    app.include_router(curriculum_router(curriculum_service))
    from ..rl.phase4.service import router as planning_router
    app.include_router(planning_router())
    from .product import router as product_router
    app.include_router(product_router())
    @app.post('/scenarios/run')
    def run_explicit_scenario(req:ExplicitScenarioRequest):
        from ..domain import Scenario,ScenarioRole
        scenario=Scenario.from_dict(req.scenario)
        if scenario.role==ScenarioRole.FINAL_TEST:
            raise ValueError('Protected final and shift scenarios are not available through this development endpoint')
        priorities=[t.priority for t in scenario.tasks]
        if priorities!=sorted(priorities,reverse=True):
            raise ValueError('Tasks must be externally ordered by descending priority')
        result=service.run_scenario(scenario,controller=req.controller,allow_fallback=req.allow_fallback)
        return {'episode_result':result.to_dict(),'mode':'explicit development scenario','training_performed':False}
    return app


app = create_app()
