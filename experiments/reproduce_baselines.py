"""Reproduce paired public baseline evaluations; never trains or evaluates held-out roles."""
from pathlib import Path
import argparse
import json
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from src.rl.phase2.evaluation import load_bank,evaluate_policy


def main(stage=1,role='validation'):
    if stage not in range(1,6) or role not in {'debugging','validation'}:
        raise ValueError('Only public debugging/validation stages are available')
    scenarios=load_bank(ROOT/'scenarios/phase2_v1',stage,role)
    directory=ROOT/'runs/reproduced_baselines'/uuid4().hex
    directory.mkdir(parents=True,exist_ok=False)
    results={}
    for name in ['random','always_stay','greedy','astar']:
        results[name]=evaluate_policy(stage,scenarios,name,output=directory/f'{name}.json')['aggregate']
    (directory/'summary.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps({'stage':stage,'role':role,'output':directory.relative_to(ROOT).as_posix(),
        'success':{name:r['success_rate'] for name,r in results.items()},'training_performed':False},indent=2))
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',type=int,choices=range(1,6),default=1)
    parser.add_argument('--role',choices=['debugging','validation'],default='validation')
    args=parser.parse_args();main(args.stage,args.role)
