"""Focused follow-up checks; execute with native checkpoint Python 3.13."""
from pathlib import Path
import sys,json,hashlib,subprocess,random,collections
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'reports/evidence'
commands=[]
for line in (ROOT/'reports/diagnostic_stdout.txt').read_text(encoding='utf-16').splitlines():
    try:
        obj=json.loads(line)
        if 'command' in obj: commands.append(obj)
    except (ValueError,UnicodeError):pass
(OUT/'commands.json').write_text(json.dumps(commands,indent=2),encoding='utf-8')
from src.env.manufacturing_env import ManufacturingEnv,Task
from src.utils.path_planning import astar_path
from src.rl.rule_based import RuleBasedAgent
import numpy as np, torch
torch.set_num_threads(1)
import src.api.main as api
results={}
results['api_actual_direct']={'health':api.health(),'plan':api.plan(api.PlanRequest(command='Move item A from storage to assembly')),
    'model_loaded':api.model is not None,'run':api.run_episode(api.RunRequest(command='Move item A from storage to assembly',use_rl=True,max_steps=2))}
original_run=api.executor.run;original_use=api.executor.use_rl;flags=[]
def spy_run(**kwargs):
    flags.append(api.executor.use_rl)
    return dict(reward=0.,steps=1,collisions=0,tasks_completed=0,total_tasks=3,success=False)
try:
    api.executor.run=spy_run;api.executor.use_rl=True
    result=api.evaluate(api.EvaluateRequest(episodes=1,use_rl=False,max_steps=1))
    results['api_evaluate_agent_label']={'actual_controller_flags':list(flags),'response':result}
    results['api_nonpositive_episodes']=api.evaluate(api.EvaluateRequest(episodes=0,use_rl=False,max_steps=1))
finally:
    api.executor.run=original_run;api.executor.use_rl=original_use
def timer_case(lifetime):
    e=ManufacturingEnv(grid_size=3,num_obstacles=0,num_tasks=1,max_steps=5,dynamic_block_prob=0)
    e.reset(seed=1);e.robot_pos=(0,0);e.tasks=[Task((2,1),(2,2),1)];e.dynamic_blocks={(0,1):lifetime}
    obs=e._compute_observation();_,r,t,tr,i=e.step(3)
    return obs,dict(reward=r,collision=i['collision'],position=e.robot_pos)
a,ra=timer_case(0);b,rb=timer_case(2)
results['timer_alias']={'equal_observations':bool(np.array_equal(a,b)),'lifetime_0':ra,'lifetime_2':rb}
rng=random.Random(429); failures=[]
for i in range(100):
    n=6;blocked={(x,y) for x in range(n) for y in range(n) if rng.random()<.2}
    start=(0,0);goal=(5,5);blocked.discard(start);blocked.discard(goal)
    todo=collections.deque([(start,0)]);seen={start};distance=None
    while todo:
        pos,d=todo.popleft()
        if pos==goal:distance=d;break
        for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            q=(pos[0]+dx,pos[1]+dy)
            if 0<=q[0]<n and 0<=q[1]<n and q not in seen and q not in blocked:
                seen.add(q);todo.append((q,d+1))
    path=astar_path(n,start,goal,blocked,{})
    if (len(path) if path is not None else None)!=distance:failures.append(i)
results['astar_bfs_reference']={'cases':100,'seed':429,'mismatches':failures}
historical={}
for f in ['models/ppo_manufacturing.zip','results/comparison.csv','results/metrics_rl.csv','results/metrics_baseline.csv','results/training_rewards.npy','results/agent_comparison.png','results/training_reward_curve.png']:
    blob=subprocess.check_output(['git','show','b6f9fd4:'+f],cwd=ROOT)
    local=(ROOT/f).read_bytes()
    historical[f]={'same_as_b6f9fd4':blob==local,'same_normalized_newlines':blob.replace(b'\r\n',b'\n')==local.replace(b'\r\n',b'\n'), 'historical_sha256':hashlib.sha256(blob).hexdigest()}
results['historical_artifacts']=historical
(OUT/'additional_checks.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
before=json.loads((OUT/'preservation_before.json').read_text())
changed=[p for p,v in before.items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=v['sha256']]
results['preservation']={'checked':len(before),'changed':changed}
(OUT/'additional_checks.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print(json.dumps(results,indent=2))
