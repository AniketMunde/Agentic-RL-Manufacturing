"""Non-destructive repository audit. No training or application/result writes.

Run with the preinstalled Python 3.10 environment, with -B.
All new outputs stay under reports/. Serialized checkpoints are repository-owned.
"""
from pathlib import Path
import ast
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports' / 'evidence'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['MPLBACKEND'] = 'Agg'
LOG = []

def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')

def command(args, name, timeout=90):
    start = time.monotonic()
    p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    (OUT / (name + '.txt')).write_text(p.stdout + '\nSTDERR:\n' + p.stderr, encoding='utf-8')
    row = dict(command=subprocess.list2cmdline(args), exit_code=p.returncode,
               seconds=round(time.monotonic()-start, 3), output=name+'.txt')
    LOG.append(row)
    print(json.dumps(row), flush=True)
    return p

def snapshot():
    paths = subprocess.check_output(['git','ls-files','-z'], cwd=ROOT).decode().split('\0')
    paths += [str(p.relative_to(ROOT)).replace('\\','/') for folder in ['models','results']
              for p in (ROOT/folder).rglob('*') if p.is_file()]
    return {p:dict(bytes=(ROOT/p).stat().st_size, sha256=hashlib.sha256((ROOT/p).read_bytes()).hexdigest())
            for p in sorted(set(paths)) if p and (ROOT/p).is_file()}

native = '--native' in sys.argv
before = json.loads((OUT/'preservation_before.json').read_text()) if native else snapshot()
if not native:
    save('preservation_before.json', before)
    command(['git','status','--short'], 'initial_git_status')
    command(['git','log','--all','--format=%H %aI %s','--stat'], 'git_history')
    command(['git','ls-files'], 'tracked_inventory')
    command(['git','check-ignore','models/ppo_manufacturing.zip','results/comparison.csv'], 'ignored_artifacts')
inventory=[]
for p in sorted(ROOT.rglob('*')):
    if not p.is_file() or any(x in p.relative_to(ROOT).parts for x in ['.git','.venv','reports']):
        continue
    row=dict(path=p.relative_to(ROOT).as_posix(), bytes=p.stat().st_size)
    if p.suffix == '.py':
        text=p.read_text(encoding='utf-8')
        tree=ast.parse(text)
        row.update(lines=len(text.splitlines()), definitions=[dict(name=n.name, line=n.lineno, end=n.end_lineno)
                   for n in ast.walk(tree) if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef))],
                   imports=[ast.unparse(n) for n in ast.walk(tree) if isinstance(n,(ast.Import,ast.ImportFrom))])
    inventory.append(row)
save('repository_inventory.json',inventory)
versions={}
for package in ['numpy','pandas','matplotlib','gymnasium','stable-baselines3','torch','torchvision',
                'fastapi','uvicorn','streamlit','pydantic','PyYAML','pillow','requests','pytest',
                'networkx','langchain','langchain-community','openai','httpx']:
    try: versions[package]=importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError: versions[package]=None
save('runtime_versions_native.json' if native else 'runtime_versions.json',dict(python=sys.version, executable=sys.executable, packages=versions))
if not native:
    command([sys.executable,'-B','-m','pytest','src/tests','-q','-p','no:cacheprovider','--junitxml=reports/evidence/pytest.xml'], 'pytest')

import numpy as np
import torch
torch.set_num_threads(1)
from src.env.manufacturing_env import ManufacturingEnv, Task
from src.rl.rule_based import RuleBasedAgent
from src.utils.path_planning import astar_path
from src.utils.metrics import compute_metrics
from src.agents import PlannerAgent, ExecutorAgent, EvaluatorAgent, RecoveryAgent
from src.rl.train import RewardTrackerCallback, build_envs
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
import yaml

checks=[]
def check(name, fn):
    try: result=fn(); row=dict(name=name, completed=True, result=result)
    except Exception as exc: row=dict(name=name, completed=False, exception=type(exc).__name__, message=str(exc), trace=traceback.format_exc())
    checks.append(row)
    print(json.dumps(row, default=str),flush=True)

def env_check():
    check_env(ManufacturingEnv(grid_size=5,num_obstacles=2,num_tasks=1,dynamic_block_prob=0), warn=True)
    return 'SB3 check_env completed; warnings in diagnostic stderr'
check('gymnasium_sb3_api', env_check)

def empty_path():
    env=ManufacturingEnv(grid_size=4,num_obstacles=0,num_tasks=1,dynamic_block_prob=0)
    env.reset(seed=5); env.tasks=[Task((1,1),(2,2),1)]; env.robot_pos=(1,1)
    return dict(astar=astar_path(4,(1,1),(1,1),set(),{}), action=RuleBasedAgent(env).compute_action())
check('compute_action_already_at_target',empty_path)
check('astar_unreachable',lambda:astar_path(3,(0,0),(2,2),{(0,1),(1,0)},{}))

def callback():
    cb=RewardTrackerCallback()
    cb.locals={'rewards':np.array([1.,10.,100.,1000.]),'dones':np.array([False,True,True,True])}
    cb._on_step()
    first=dict(rewards=list(cb.episode_rewards), current=cb.current_reward)
    cb.locals={'rewards':np.array([2.,20.,200.,2000.]),'dones':np.array([True,False,False,False])}
    cb._on_step()
    return dict(after_other_envs_finish=first, recorded=cb.episode_rewards)
check('callback_four_env_accounting',callback)

def stale_path():
    env=ManufacturingEnv(grid_size=4,num_obstacles=0,num_tasks=1,dynamic_block_prob=0)
    env.reset(seed=3);env.tasks=[Task((1,3),(3,3),1)];env.robot_pos=(1,0)
    agent=RuleBasedAgent(env); first=agent.compute_action()
    env.obstacles=[(1,1)]; _,_,_,_,info=env.step(first)
    second=agent.compute_action()
    return dict(first=first,collision=info['collision'],position=env.robot_pos,remaining_path=agent.current_path, second=second)
check('executor_incremental_path_after_collision',stale_path)

def observation_alias():
    env=ManufacturingEnv(grid_size=4,num_obstacles=0,num_tasks=2,dynamic_block_prob=0)
    env.reset(seed=3);env.robot_pos=(0,0);env.tasks=[Task((0,1),(3,3),3),Task((1,0),(2,2),1)]
    a=env._compute_observation(); _,ra,*_=env.step(3)
    env.robot_pos=(0,0);env.current_task_index=0
    env.tasks=[Task((1,0),(2,2),3),Task((0,1),(3,3),1)]
    b=env._compute_observation(); _,rb,*_=env.step(3)
    return dict(equal_observations=bool(np.array_equal(a,b)), same_action=3,reward_a=ra,reward_b=rb)
check('hidden_active_task_counterexample',observation_alias)

def reward_accounting():
    e=ManufacturingEnv(grid_size=3,num_obstacles=0,num_tasks=1,max_steps=5,dynamic_block_prob=0)
    e.reset(seed=1); e.robot_pos=(0,0); e.tasks=[Task((0,1),(0,2),3)]
    rows=[]
    for action in [0,3,3]:
        _,r,t,tr,i=e.step(action); rows.append(dict(action=action,reward=r,terminated=t,truncated=tr,info=i))
    return rows
check('exact_reward_events',reward_accounting)

def command_invariance():
    e=ManufacturingEnv(grid_size=4,num_obstacles=1,num_tasks=1,max_steps=50,dynamic_block_prob=0)
    ex=ExecutorAgent(e,use_rl=False); p=PlannerAgent(); outcomes=[]
    for command_text in ['Move item A from storage to assembly','Move item B from warehouse to delivery']:
        e._rng.seed(71); result=ex.run(p.plan(command_text),max_steps=50)
        outcomes.append(dict(plan=p.plan(command_text),tasks=[t.__dict__.copy() for t in e.tasks],result=result))
    return dict(outcomes=outcomes, identical_tasks=outcomes[0]['tasks']==outcomes[1]['tasks'],identical_results=outcomes[0]['result']==outcomes[1]['result'])
check('instruction_does_not_control_environment',command_invariance)
def zero_retry():
    e=ManufacturingEnv(grid_size=4,num_obstacles=0,num_tasks=1)
    return RecoveryAgent(e,PlannerAgent(),ExecutorAgent(e),EvaluatorAgent(),max_retries=0).recover('Move item A from x to y')
check('recovery_zero_retries',zero_retry)

config=yaml.safe_load((ROOT/'config.yaml').read_text())
def vector_shapes():
    v=build_envs(config);obs=v.reset(); next_obs,rewards,dones,infos=v.step(np.array([4]*4)); v.close()
    return dict(reset_shape=obs.shape, step_shape=next_obs.shape, reward_shape=rewards.shape, done_shape=dones.shape)
check('vectorized_environment_shapes',vector_shapes)

with zipfile.ZipFile(ROOT/'models/ppo_manufacturing.zip') as archive:
    data=json.loads(archive.read('data'))
    simple={k:v for k,v in data.items() if not isinstance(v,dict) or ':serialized:' not in v}
    save('checkpoint_archive.json',dict(members=archive.namelist(),metadata=simple,
          system_info=archive.read('system_info.txt').decode() if 'system_info.txt' in archive.namelist() else None))
save('diagnostic_checks.json',checks)
if native:
    LOG=json.loads((OUT/'commands.json').read_text()) if (OUT/'commands.json').exists() else []
else:
    save('commands.json',LOG)
try:
    model=PPO.load(ROOT/'models/ppo_manufacturing.zip',device='cpu')
except Exception as exc:
    save('checkpoint_load_pinned_failure.json',dict(exception=type(exc).__name__,message=str(exc),trace=traceback.format_exc()))
    raise
save('checkpoint_loaded.json',dict(policy=str(model.policy),parameters=sum(p.numel() for p in model.policy.parameters()),
     tensor_shapes={k:list(v.shape) for k,v in model.policy.state_dict().items()},
     num_timesteps=model.num_timesteps,n_envs=model.n_envs,n_steps=model.n_steps,batch_size=model.batch_size,
     n_epochs=model.n_epochs,gamma=model.gamma,gae_lambda=model.gae_lambda,ent_coef=model.ent_coef,
     vf_coef=model.vf_coef,max_grad_norm=model.max_grad_norm,clip_range=model.clip_range(1),
     clip_range_vf=model.clip_range_vf,target_kl=model.target_kl,seed=model.seed,learning_rate=model.learning_rate,
     optimizer=str(model.policy.optimizer),observation_space=str(model.observation_space), action_space=str(model.action_space)))

import csv
saved_results={}
for filename in ['metrics_rl.csv','metrics_baseline.csv']:
    rows=list(csv.DictReader((ROOT/'results'/filename).open()))
    converted=[{k:(v=='True' if k=='success' else float(v)) for k,v in row.items()} for row in rows]
    rewards=[r['reward'] for r in converted]
    saved_results[filename]=dict(n=len(rows),aggregate=compute_metrics(converted),reward_std=float(np.std(rewards,ddof=1)),
        reward_min=min(rewards),reward_max=max(rewards),rows=converted)
rewards=np.load(ROOT/'results/training_rewards.npy',allow_pickle=False)
saved_results['training_rewards.npy']=dict(shape=rewards.shape,dtype=str(rewards.dtype),minimum=float(rewards.min()),
    maximum=float(rewards.max()),mean=float(rewards.mean()),std=float(rewards.std()),first10=rewards[:10].tolist(),
    last10=rewards[-10:].tolist(),first20_mean=float(rewards[:20].mean()),last20_mean=float(rewards[-20:].mean()))
save('existing_results_analysis.json',saved_results)

paired=[]
for seed in range(20):
    env=ManufacturingEnv(**config['env'],seed=seed)
    obs,info=env.reset(); initial=dict(robot=env.robot_pos,obstacles=sorted(env.obstacles),tasks=info['tasks'])
    total=0.;collisions=0;actions={str(a):0 for a in range(5)}
    while True:
        action=int(model.predict(obs,deterministic=True)[0]);actions[str(action)]+=1
        obs,r,term,trunc,i=env.step(action); total+=r;collisions+=int(i['collision'])
        if term or trunc:break
    rl=dict(reward=total,steps=env.step_count,collisions=collisions,tasks_completed=env.current_task_index,
            total_tasks=len(env.tasks),success=env.current_task_index==len(env.tasks),actions=actions)
    env2=ManufacturingEnv(**config['env'],seed=seed)
    # Capture baseline's actual reset scenario without adding a second reset.
    original_reset=env2.reset
    baseline_initial=[]
    def capture_reset(*args,**kwargs):
        ob,inf=original_reset(*args,**kwargs)
        baseline_initial.append(dict(robot=env2.robot_pos,obstacles=sorted(env2.obstacles),tasks=inf['tasks']))
        return ob,inf
    env2.reset=capture_reset
    baseline=RuleBasedAgent(env2).run_episode()
    paired.append(dict(seed=seed,initial_equal=initial==baseline_initial[0],initial=initial,ppo=rl,baseline=baseline))
save('seeded_checkpoint_diagnostic.json',dict(note='Lightweight inference only; constructor seeds 0..19, same initial scenes; action-dependent stochastic draws can diverge. Not retraining or a generalization benchmark.',
    aggregate_ppo=compute_metrics([r['ppo'] for r in paired]),aggregate_baseline=compute_metrics([r['baseline'] for r in paired]),episodes=paired))
print('Seeded inference diagnostic complete',flush=True)

def api_checks():
    from fastapi.testclient import TestClient
    import src.api.main as api
    client=TestClient(api.app)
    health=client.get('/health')
    plan=client.post('/plan',json={'command':'Move item A from storage to assembly'})
    run=client.post('/run_episode',json={'command':'Move item A from storage to assembly','use_rl':True,'max_steps':2})
    original_run=api.executor.run; original_use=api.executor.use_rl;flags=[]
    def spy_run(**kwargs):
        flags.append(api.executor.use_rl)
        return dict(reward=0.,steps=1,collisions=0,tasks_completed=0,total_tasks=3,success=False)
    try:
        api.executor.run=spy_run;api.executor.use_rl=True
        evaluate=client.post('/evaluate',json={'episodes':1,'use_rl':False,'max_steps':1})
    finally:
        api.executor.run=original_run;api.executor.use_rl=original_use
    return dict(health=dict(status=health.status_code,body=health.json()),plan=dict(status=plan.status_code,body=plan.json()),
        actual_run=dict(status=run.status_code,body=run.json()),evaluate_with_spy=dict(status=evaluate.status_code,body=evaluate.json(),actual_use_rl_flags=flags))
check('api_inprocess',api_checks)

def dashboard_checks():
    import src.dashboard.dashboard as dashboard
    events=[]
    class Slot:
        def __getattr__(self,name):
            def emit(*args,**kwargs):
                if name=='dataframe' and args and isinstance(args[0],list) and args[0] and 'Controller' in args[0][0]:
                    events.append(args[0][-1])
            return emit
    original_empty=dashboard.st.empty;original_sleep=dashboard.time.sleep;original_load=dashboard.load_model
    try:
        dashboard.st.empty=lambda:Slot(); dashboard.time.sleep=lambda _:None
        real=dashboard.run_live_episode(True,3,0)
        real_events=list(events);events.clear()
        dashboard.load_model=lambda:None
        fallback=dashboard.run_live_episode(True,3,0)
        return dict(real_checkpoint_result=real,real_checkpoint_actions=real_events,missing_model_result=fallback,missing_model_actions=events)
    finally:
        dashboard.st.empty=original_empty;dashboard.time.sleep=original_sleep;dashboard.load_model=original_load
check('dashboard_loop_headless_instrumentation',dashboard_checks)

save('diagnostic_checks.json',checks)
save('commands.json',LOG)
after=snapshot();save('preservation_after.json',after)
save('preservation_check.json',dict(files_checked=len(before),identical=before==after,
    changed=[p for p in before if before[p]!=after.get(p)]))
print('Preservation:',before==after,'files:',len(before),flush=True)
