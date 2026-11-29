"""Corroborate historical fresh-scene retry using isolated archived source."""
from pathlib import Path
import json,os,subprocess,sys,tempfile,zipfile
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'reports/rehabilitation_phase1/evidence'
script='''
import json
from src.env.manufacturing_env import ManufacturingEnv
from src.agents import PlannerAgent,ExecutorAgent,EvaluatorAgent,RecoveryAgent,Orchestrator
env=ManufacturingEnv(grid_size=4,num_obstacles=0,num_tasks=1,max_steps=1,dynamic_block_prob=0,seed=71)
original=env.reset;resets=[]
def reset(*args,**kwargs):
    obs,info=original(*args,**kwargs)
    resets.append(dict(robot=env.robot_pos,tasks=info['tasks'],step_count=env.step_count))
    return obs,info
env.reset=reset
p=PlannerAgent();ex=ExecutorAgent(env);ev=EvaluatorAgent();rec=RecoveryAgent(env,p,ex,ev,max_retries=1)
out=Orchestrator(env,p,ex,ev,rec).run_command('Move item A from storage to assembly',max_steps=1)
assert len(resets)==2 and resets[0]!=resets[1]
assert out['metrics']['avg_steps']==1 and out['recovery']['steps']==1
print(json.dumps(dict(resets=resets,outcome=out,actual_total_steps=2),indent=2))
'''
with tempfile.TemporaryDirectory(prefix='historical-source-',dir=OUT) as temporary:
    target=Path(temporary).resolve()
    assert target.is_relative_to(OUT.resolve())  # also bounds automatic recursive temp cleanup
    with zipfile.ZipFile(ROOT/'artifacts/historical_v1/snapshot.zip') as archive:
        for name in archive.namelist():
            if (name.startswith('src/') and name.endswith('.py')) or name=='config.yaml':
                path=target/name;assert path.resolve().is_relative_to(target)
                path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(archive.read(name))
    proc=subprocess.run([sys.executable,'-B','-c',script],cwd=target,
        env=dict(os.environ,PYTHONPATH=str(target),PYTHONDONTWRITEBYTECODE='1'),capture_output=True,text=True)
    (OUT/'archived_recovery_stderr.txt').write_text(proc.stderr,encoding='utf-8')
    if proc.returncode:raise RuntimeError(proc.stderr)
    data=json.loads(proc.stdout)
    data['scope']='Archived source follow-up after live rehabilitation; not a current v2 execution.'
    (OUT/'archived_recovery.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    print(json.dumps({'archived_reset_count':len(data['resets']),'actual_total_steps':data['actual_total_steps'],
        'reported_original_average_steps':data['outcome']['metrics']['avg_steps']},indent=2))
