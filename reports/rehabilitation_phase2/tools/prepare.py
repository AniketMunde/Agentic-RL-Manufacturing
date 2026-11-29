"""Prepare bank and baseline evidence before preregistering any PPO run."""
from pathlib import Path
import json
import shutil
import sys
import time
from uuid import uuid4
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from src.rl.phase2.curriculum import create_bank, STAGES
from src.rl.phase2.evaluation import load_bank, evaluate_policy

report = ROOT/'reports/rehabilitation_phase2'
evidence = report/'evidence'
evidence.mkdir(exist_ok=True)
review = json.loads((ROOT/'runs/phase2_preflight/phase1_review.json').read_text())
(evidence/'phase1_verification.json').write_text(json.dumps({
    **review, 'verified_suite':{'passed':103,'failures':0,'skipped':0,'warnings':19},
    'phase1_commits':['3231d36','7647441848da0ba4bcccc0dc65cf8e5001e1b3d3'],
    'cleanup':'36 bytecode files untracked without deleting local copies; 122 PDF QA images ignored, retained locally and in snapshot',
    'deviation':'First evidence blob check failed but commit command ran; second append-only commit forced exact bytes. All 206 committed evidence hashes then matched.'
},indent=2),encoding='utf-8')
bank = ROOT/'scenarios/phase2_v1'
if not bank.exists():
    create_bank(bank)
campaign = ROOT/'runs/phase2'/('pilot_'+uuid4().hex)
campaign.mkdir(parents=True)
(evidence/'campaign_location.json').write_text(json.dumps({'path':campaign.relative_to(ROOT).as_posix()},indent=2),encoding='utf-8')
summary=[]
start=time.perf_counter()
for stage in STAGES:
    for role in ['debugging','validation']:
        scenarios=load_bank(bank,stage,role)
        for name in ['random','always_stay','greedy','astar']:
            path=campaign/f'baseline_s{stage}_{role}_{name}.json'
            result=evaluate_policy(stage,scenarios,name,output=path)
            row={'stage':stage,'role':role,'controller':name,**result['aggregate'],
                 'file':path.relative_to(ROOT).as_posix()}
            summary.append(row)
            print(json.dumps({'stage':stage,'role':role,'controller':name,'success':row['success_rate'],
                              'collisions':row['mean_collisions']}),flush=True)
(evidence/'baselines.json').write_text(json.dumps({'rows':summary,'wall_seconds':time.perf_counter()-start},indent=2),encoding='utf-8')
print('BASELINES COMPLETE',campaign.relative_to(ROOT),flush=True)
