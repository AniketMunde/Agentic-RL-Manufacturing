"""Request-isolated mission execution and paired scenario evaluation."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import replace
import json
import hashlib
import importlib.metadata
import subprocess
import sys
import math
from pathlib import Path
from uuid import uuid4
import yaml
from .agents.planner_agent import PlannerAgent
from .domain import Scenario, ScenarioRole, integer, jsonable
from .env import ManufacturingEnv
from .execution import RolloutRunner, select_controller
from .recovery import RecoveryPolicy
from .scenarios import LocationRegistry, generate_scenario, scenario_fingerprint
from .utils.metrics import compute_metrics

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    path = Path(path) if path else ROOT/'config.yaml'
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(config, dict) or 'env' not in config or 'locations' not in config:
        raise ValueError('Phase 1 configuration requires env and locations mappings')
    return config


class ExecutionService:
    """Holds configuration only. Each run owns its env/controller/recovery/context."""
    def __init__(self, config=None, *, run_root=None):
        self._config = deepcopy(config if config is not None else load_config())
        if (not isinstance(self._config,dict) or set(self._config)-{'env','rl','agent','locations'}
                or not {'env','locations'} <= self._config.keys()):
            raise ValueError('Unknown or malformed top-level configuration')
        self.registry = LocationRegistry(self._config['locations'])
        cfg = self._config['env']
        if not isinstance(cfg,dict) or set(cfg)-{'grid_size','num_obstacles','num_tasks','max_steps','dynamic_block_prob','observation_mode','initial_robot'}:
            raise ValueError('Unknown or malformed environment configuration')
        if not {'grid_size','num_obstacles','num_tasks','max_steps','dynamic_block_prob'} <= cfg.keys():
            raise ValueError('Missing required environment configuration')
        checked = dict(cfg); checked.pop('initial_robot',None)
        validation_env = ManufacturingEnv(**checked)
        for name in self._config['locations']:
            point = self.registry.resolve(name)
            if not all(0 <= value < cfg['grid_size'] for value in point):
                raise ValueError(f'Configured location outside grid: {name}')
        from .domain import coordinate
        initial = coordinate(cfg.get('initial_robot',[0,0]),'initial_robot')
        if not all(v < cfg['grid_size'] for v in initial): raise ValueError('Initial robot outside grid')
        agent_config = self._config.get('agent',{})
        if set(agent_config)-{'max_retries'}: raise ValueError('Unknown agent configuration; Phase 1 uses deterministic recovery only')
        integer(agent_config.get('max_retries',10),'max_retries')
        rl_config = self._config.get('rl',{})
        if set(rl_config)-{'total_timesteps','learning_rate','n_envs','gamma','gae_lambda','model_path','seed'}:
            raise ValueError('Unknown RL configuration')
        for key,default in [('n_envs',1),('total_timesteps',50000),('seed',42)]:
            integer(rl_config.get(key,default),key,0 if key=='seed' else 1)
        for key,default in [('learning_rate',.0003),('gamma',.99),('gae_lambda',.95)]:
            value=rl_config.get(key,default)
            if (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value)
                    or (value <= 0 if key=='learning_rate' else not 0 <= value <= 1)):
                raise ValueError(f'Invalid {key}')
        validation_env.close()
        self.run_root = Path(run_root) if run_root is not None else ROOT/'runs/phase1'

    def plan(self, command):
        return PlannerAgent(registry=self.registry).plan(command)

    def scenario_for_command(self, command, *, seed=0, max_steps=None, role=ScenarioRole.DEVELOPMENT):
        plan = self.plan(command)
        cfg = self._config['env']
        horizon = cfg['max_steps'] if max_steps is None else integer(max_steps,'max_steps',1)
        scenario = generate_scenario(grid_shape=(cfg['grid_size'],cfg['grid_size']),
            num_obstacles=cfg['num_obstacles'],num_tasks=len(plan.tasks),max_steps=horizon,
            dynamic_block_prob=cfg['dynamic_block_prob'],seed=seed,role=role,plan=plan,
            initial_robot=tuple(cfg.get('initial_robot',[0,0])),observation_mode=cfg.get('observation_mode','full'))
        return plan,scenario

    def run_scenario(self, scenario: Scenario, *, controller='astar', allow_fallback=False,
                     max_steps=None, on_step=None, persist=True, allow_final_test=False):
        # Roundtrip validates and copies caller-owned tasks before every execution.
        scenario = Scenario.from_dict(scenario.to_dict())
        if scenario.role == ScenarioRole.FINAL_TEST and not allow_final_test:
            raise ValueError('Final held-out scenarios require an explicit final-evaluation opt-in')
        env = ManufacturingEnv(scenario=scenario)
        rl = self._config.get('rl',{})
        model_path = Path(rl.get('model_path','models/ppo_manufacturing.zip'))
        if not model_path.is_absolute(): model_path = ROOT/model_path
        agent, metadata = select_controller(env,controller,model_path=model_path,allow_fallback=allow_fallback)
        recovery = RecoveryPolicy(self._config.get('agent',{}).get('max_retries',10),allow_fallback)
        try:
            result = RolloutRunner(env,agent,metadata,recovery,on_step=on_step).run(scenario=scenario,max_steps=max_steps)
        finally:
            env.close()
        if persist:
            directory = self.run_root/uuid4().hex
            directory.mkdir(parents=True,exist_ok=False)
            payloads = {'scenario.json':scenario.to_dict(),'result.json':result.to_dict(),
                        'run_manifest.json':{'version':'phase1_run_v1','scenario_sha256':scenario_fingerprint(scenario),
                            'observation_contract':env.observation_contract(),'reward_version':result.reward_version,
                            'controller':jsonable(result.controller),'phase2_training_performed':False,
                            'configuration':deepcopy(self._config),'operating_mode':scenario.operating_mode,
                            'python':sys.version,'dependencies':{p:importlib.metadata.version(p) for p in
                                ['numpy','gymnasium','stable-baselines3','torch','fastapi','streamlit']},
                            'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip(),
                            'source_sha256':{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted((ROOT/'src').rglob('*.py'))}}}
            for name,data in payloads.items():
                with (directory/name).open('x',encoding='utf-8') as stream: json.dump(data,stream,indent=2)
        return result

    def run_command(self, command, *, controller='astar',seed=0,max_steps=None,allow_fallback=False,on_step=None,persist=True):
        plan,scenario = self.scenario_for_command(command,seed=seed,max_steps=max_steps)
        result = self.run_scenario(scenario,controller=controller,allow_fallback=allow_fallback,on_step=on_step,persist=persist)
        return {'plan':jsonable(plan),'episode_result':result.to_dict(),'metrics':compute_metrics([result.to_dict()])}

    def evaluate(self, scenarios, *, controllers=('astar',), allow_fallback=False,persist=True,allow_final_test=False):
        scenarios = tuple(scenarios)
        if not scenarios: raise ValueError('At least one scenario is required')
        if not controllers or len(set(controllers)) != len(controllers): raise ValueError('Controllers must be nonempty and unique')
        if len({s.scenario_id for s in scenarios}) != len(scenarios): raise ValueError('Scenario identities must be unique')
        results = {}
        for controller in controllers:
            rows = [self.run_scenario(s,controller=controller,allow_fallback=allow_fallback,persist=persist,
                        allow_final_test=allow_final_test).to_dict() for s in scenarios]
            results[controller] = {'requested_controller':controller,
                'effective_controllers':sorted({r['controller']['effective_controller'] for r in rows}),
                'metrics':compute_metrics(rows),'results':rows}
        return {'scenario_ids':[s.scenario_id for s in scenarios],
                'scenario_fingerprints':[scenario_fingerprint(s) for s in scenarios],
                'event_semantics':'exogenous_schedule_v1','comparisons':results}
