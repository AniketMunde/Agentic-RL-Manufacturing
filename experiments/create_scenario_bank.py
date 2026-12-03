"""Generate serialized splits only; never executes final-test scenarios or trains."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from src.domain import ScenarioRole
from src.scenarios import generate_scenario,save_scenario,scenario_fingerprint
from src.service import load_config

SEEDS={'development':list(range(100,108)),'training':list(range(1000,1032)),
       'validation':list(range(2000,2008)),'final_test':list(range(3000,3016))}


def create_bank(output,config_path=None):
    output=Path(output)
    if output.exists():raise FileExistsError('Refusing to replace an existing scenario bank')
    config=load_config(config_path);env=config['env'];output.mkdir(parents=True)
    files=[]
    for role,seeds in SEEDS.items():
        for seed in seeds:
            scenario=generate_scenario(grid_shape=(env['grid_size'],env['grid_size']),
                num_obstacles=env['num_obstacles'],num_tasks=env['num_tasks'],max_steps=env['max_steps'],
                dynamic_block_prob=env['dynamic_block_prob'],seed=seed,role=ScenarioRole(role),
                observation_mode=env.get('observation_mode','full'),scenario_id=f'{role}-v2-{seed}')
            path=output/role/(scenario.scenario_id+'.json');save_scenario(scenario,path)
            files.append({'path':path.relative_to(output).as_posix(),'scenario_id':scenario.scenario_id,
                          'role':role,'seed':seed,'sha256':scenario_fingerprint(scenario)})
    manifest={'version':'scenario_bank_v2','generator':'bounded_connected_grid_v2','seeds':SEEDS,
              'event_semantics':'exogenous_schedule_v1','files':files,
              'final_test_policy':'Frozen; no tuning or Phase 1 rollout execution on final-test bank.',
              'configuration':config['env']}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='scenarios/v2');parser.add_argument('--config')
    args=parser.parse_args();manifest=create_bank(args.output,args.config)
    print(json.dumps({role:len(seeds) for role,seeds in manifest['seeds'].items()},indent=2))
