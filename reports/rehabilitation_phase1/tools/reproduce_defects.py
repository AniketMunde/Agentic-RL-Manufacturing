"""Reproduce original defects before editing application source; writes new evidence only."""
from pathlib import Path
import json, subprocess, sys, traceback
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
OUT=ROOT/'reports/rehabilitation_phase1/evidence';OUT.mkdir(parents=True,exist_ok=True)
import numpy as np
from src.env.manufacturing_env import ManufacturingEnv,Task
from src.rl.rule_based import RuleBasedAgent
from src.rl.train import RewardTrackerCallback
from src.agents import PlannerAgent,ExecutorAgent,EvaluatorAgent,RecoveryAgent
rows=[]
def probe(name,fn):
    try:rows.append({'name':name,'result':fn()})
    except Exception as exc:rows.append({'name':name,'exception':type(exc).__name__,'message':str(exc),'trace':traceback.format_exc()})
def at_goal():
    e=ManufacturingEnv(grid_size=4,num_obstacles=0,num_tasks=1,dynamic_block_prob=0);e.reset(seed=1)
    e.robot_pos=(1,1);e.tasks=[Task((1,1),(2,2),1)]
    return RuleBasedAgent(e).compute_action()
probe('empty_path_crash',at_goal)
def zero_retries():
    e=ManufacturingEnv(grid_size=4,num_obstacles=0,num_tasks=1)
    return RecoveryAgent(e,PlannerAgent(),ExecutorAgent(e),EvaluatorAgent(),max_retries=0).recover('Move item A from x to y')
probe('zero_retry_crash',zero_retries)
def callback():
    c=RewardTrackerCallback();c.locals={'rewards':np.array([1.,10.]),'dones':np.array([False,True])};c._on_step()
    return {'recorded_returns':c.episode_rewards,'current':c.current_reward}
probe('callback_omits_second_environment',callback)
def alias():
    e=ManufacturingEnv(grid_size=4,num_obstacles=0,num_tasks=2,dynamic_block_prob=0);e.reset(seed=1);e.robot_pos=(0,0)
    e.tasks=[Task((0,1),(3,3),3),Task((1,0),(2,2),1)];a=e._compute_observation();_,ra,*_=e.step(3)
    e.robot_pos=(0,0);e.current_task_index=0;e.tasks=[Task((1,0),(2,2),3),Task((0,1),(3,3),1)]
    b=e._compute_observation();_,rb,*_=e.step(3)
    return {'same_observation':bool(np.array_equal(a,b)),'rewards':[ra,rb]}
probe('hidden_goal_alias',alias)
def ignored_plan():
    e=ManufacturingEnv(grid_size=4,num_obstacles=1,num_tasks=1,dynamic_block_prob=0);ex=ExecutorAgent(e);p=PlannerAgent();result=[]
    for command in ['Move item A from storage to assembly','Move item B from warehouse to delivery']:
        e._rng.seed(71);r=ex.run(p.plan(command),max_steps=50);result.append({'tasks':[t.__dict__.copy() for t in e.tasks],'result':r})
    return {'different_commands_same_mission':result[0]==result[1],'runs':result}
probe('ignored_instruction',ignored_plan)
def stale_cache():
    e=ManufacturingEnv(grid_size=4,num_obstacles=0,num_tasks=1,dynamic_block_prob=0);e.reset(seed=1)
    e.robot_pos=(1,0);e.tasks=[Task((1,3),(3,3),1)];c=RuleBasedAgent(e);a=c.compute_action();e.obstacles=[(1,1)]
    info=e.step(a)[-1];return {'collision':info['collision'],'next_action':c.compute_action(),'remaining_cache':c.current_path}
probe('stale_path_after_collision',stale_cache)
def api():
    from fastapi.testclient import TestClient
    import src.api.main as api
    original=api.executor.run;original_flag=api.executor.use_rl;seen=[]
    def spy(**kwargs):
        seen.append(api.executor.use_rl)
        return dict(reward=0.,steps=1,collisions=0,tasks_completed=0,total_tasks=1,success=False)
    try:
        api.executor.run=spy;api.executor.use_rl=True
        with TestClient(api.app) as client:
            r=client.post('/evaluate',json={'episodes':1,'use_rl':False,'max_steps':1})
            invalid=client.post('/evaluate',json={'episodes':0,'use_rl':False,'max_steps':1})
        return {'http_status':r.status_code,'actual_use_rl':seen[0],'reported':r.json()['agent_type'],
                'zero_episode_http_status':invalid.status_code,'zero_episode_result_count':len(invalid.json()['results'])}
    finally:api.executor.run=original;api.executor.use_rl=original_flag
probe('real_http_controller_label_and_zero_count',api)
def checkpoint():
    from stable_baselines3 import PPO
    return str(PPO.load(ROOT/'models/ppo_manufacturing.zip',device='cpu'))
probe('pinned_checkpoint_incompatibility',checkpoint)
test=subprocess.run([sys.executable,'-B','-m','pytest','src/tests','-q','-p','no:cacheprovider',
                     '--junitxml=reports/rehabilitation_phase1/evidence/before_pytest.xml'],cwd=ROOT,capture_output=True,text=True)
(OUT/'before_pytest.txt').write_text(test.stdout+'\n'+test.stderr,encoding='utf-8')
(OUT/'original_defects.json').write_text(json.dumps({'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip(),
    'pytest_exit':test.returncode,'probes':rows},indent=2),encoding='utf-8')
print(json.dumps({'pytest_exit':test.returncode,'probes':rows},indent=2))
