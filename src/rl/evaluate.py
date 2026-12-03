"""Canonical paired evaluation. Writes unique phase1 runs, never historical results."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from ..domain import ScenarioRole, integer
from ..scenarios import generate_scenario, load_scenario
from ..service import ExecutionService, load_config


def build_env(config):
    from ..env import ManufacturingEnv
    kwargs = dict(config['env']); kwargs.pop('initial_robot',None)
    return ManufacturingEnv(**kwargs)


def evaluate_scenarios(scenarios, *, controllers=('astar',),config=None,run_root=None,
                       allow_fallback=False,allow_final_test=False,persist=True):
    return ExecutionService(config,run_root=run_root).evaluate(scenarios,controllers=controllers,
        allow_fallback=allow_fallback,allow_final_test=allow_final_test,persist=persist)


def main(config_path='config.yaml',model_path=None,episodes=8,*,scenario_paths=None,
         controllers=('astar',),allow_fallback=False,allow_final_test=False,output_root=None):
    integer(episodes,'episodes',1)
    config = load_config(config_path)
    if model_path is not None: config['rl']['model_path'] = str(model_path)
    service = ExecutionService(config,run_root=output_root)
    if scenario_paths:
        scenarios = [load_scenario(p) for p in scenario_paths]
    else:
        cfg = config['env']
        scenarios = [generate_scenario(grid_shape=(cfg['grid_size'],cfg['grid_size']),
            num_obstacles=cfg['num_obstacles'],num_tasks=cfg['num_tasks'],max_steps=cfg['max_steps'],
            dynamic_block_prob=cfg['dynamic_block_prob'],seed=100+i,role=ScenarioRole.DEVELOPMENT,
            observation_mode=cfg.get('observation_mode','full')) for i in range(episodes)]
    result = service.evaluate(scenarios,controllers=controllers,allow_fallback=allow_fallback,
                              allow_final_test=allow_final_test)
    print(json.dumps({k:{'metrics':v['metrics'],'effective_controllers':v['effective_controllers']}
                      for k,v in result['comparisons'].items()},indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Paired explicit-scenario evaluation')
    parser.add_argument('--config',default='config.yaml')
    parser.add_argument('--model')
    parser.add_argument('--episodes',type=int,default=8)
    parser.add_argument('--controllers',nargs='+',choices=['astar','ppo'],default=['astar'])
    parser.add_argument('--scenario',action='append')
    parser.add_argument('--allow-fallback',action='store_true')
    parser.add_argument('--allow-final-test',action='store_true')
    parser.add_argument('--output-root')
    args = parser.parse_args()
    main(args.config,args.model,args.episodes,scenario_paths=args.scenario,controllers=args.controllers,
         allow_fallback=args.allow_fallback,allow_final_test=args.allow_final_test,output_root=args.output_root)
