"""Explicit, hash-bound CPU experiments; importing this module never trains."""
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import Logger
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from ..phase2.curriculum import CurriculumEnv, GENERATOR_VERSION, STAGES
from ..phase2.evaluation import evaluate_policy, load_bank
from ..phase2.pilot import build_model, inspect_model, Diagnostics, JsonLogger, memory_bytes, selection_key
from ..phase2.protocol import ROOT, sha256
from .control import REPORT, Program, read, exclusive, validate, check_preservation
from .reward import MatchedReward

class BoundaryStop(RuntimeError):pass

class CampaignDiagnostics(Diagnostics):
    def __init__(self,maximum,program,row):
        super().__init__(maximum,time.perf_counter(),float('inf'),2**63)
        self.program,self.row=program,row
        self.completed_seconds=0.;self.segment_start=None
        self.external=np.zeros(4);self.shaping=np.zeros(4)
        self.reward_rows=[]
    def elapsed(self):
        return self.completed_seconds+(time.perf_counter()-self.segment_start if self.segment_start else 0.)
    def _on_rollout_start(self):
        self.program.progress(self.row['run_id'],int(self.model.num_timesteps),self.elapsed())
        ledger=read(self.program.root/'RESOURCE_BUDGET_LEDGER.json')
        if (ROOT/'runs/combined/STOP').exists() or ledger['actual_training_wall_seconds']>=86400:
            raise BoundaryStop('Requested stop or training wall limit at a rollout boundary')
    def _on_step(self):
        result=super()._on_step()
        for i,info in enumerate(self.locals['infos']):
            self.external[i]+=info['external_reward'];self.shaping[i]+=info['shaping_reward']
            if self.locals['dones'][i]:
                self.reward_rows.append({'global_timestep':int(self.num_timesteps),'slot':i,
                    'external_return':float(self.external[i]),'shaping_return':float(self.shaping[i])})
                self.external[i]=self.shaping[i]=0.
        if not result:raise FloatingPointError(self.stop_reason)
        return True

def vector_for(p,seed):
    factories=[]
    for rank in range(4):
        def factory(rank=rank):
            return Monitor(MatchedReward(CurriculumEnv(p['stage'],stream_seed=seed+rank),
                        shaping=p['experiment']=='shaping',gamma=p['ppo']['gamma']),
                        info_keywords=('tasks_completed','success','termination_reason'))
        factories.append(factory)
    vector=DummyVecEnv(factories);vector.seed(seed);return vector

def train_one(p,digest,program,seed):
    directory=ROOT/'runs/combined'/f"{p['experiment']}_seed{seed}_{uuid4().hex}"
    row=program.reserve(p['experiment'],seed,digest,directory.relative_to(ROOT).as_posix())
    directory.mkdir(exist_ok=False)
    exclusive(directory/'frozen_protocol.json',p)
    maximum=p['per_seed_transitions'];stage=p['stage'];started=time.perf_counter();cpu=time.process_time()
    # Load reference BEFORE the constructor seeds the actual experiment: PPO.load
    # itself initializes a policy and must not perturb the matched training RNG.
    reference=PPO.load(ROOT/p['reference_initial_checkpoints'][str(seed)],device='cpu') if stage==1 else None
    vector=vector_for(p,seed);model=build_model(vector,seed,p['ppo'])
    inspection=inspect_model(model);exclusive(directory/'model_inspection.json',inspection)
    if stage==1:
        assert all(torch.equal(v,reference.policy.state_dict()[k]) for k,v in model.policy.state_dict().items())
        assert model.policy.optimizer.state_dict()==reference.policy.optimizer.state_dict()
        del reference
    logger=JsonLogger(directory/'optimization.jsonl');model.set_logger(Logger(str(directory),[logger]))
    callback=CampaignDiagnostics(maximum,program,row)
    validation=load_bank(ROOT/Path(p['bank_manifest']).parent,stage,'validation')
    evaluations=[];best=None;gradients={};training_seconds=0.;training_cpu=0.
    def hook(name):
        def record(gradient):
            value=float(gradient.norm())
            if not math.isfinite(value):raise FloatingPointError('Nonfinite gradient')
            gradients[name]=value
        return record
    handles=[param.register_hook(hook(name)) for name,param in model.policy.named_parameters()]
    def checkpoint():
        collected=int(model.num_timesteps);path=directory/f'checkpoint_{collected:06d}.zip'
        if path.exists():raise FileExistsError(path)
        model.save(path);checkpoint_hash=sha256(path)
        evaluation=evaluate_policy(stage,validation,'ppo',model=model,checkpoint_hash=checkpoint_hash,
                                  output=directory/f'validation_{collected:06d}.json')
        entry={'collected':collected,'checkpoint':path.relative_to(ROOT).as_posix(),
               'sha256':checkpoint_hash,'evaluation':evaluation['aggregate']}
        evaluations.append(entry)
        env=CurriculumEnv(stage,fixed_scenario=validation[0])
        manifest={'experiment_id':row['run_id'],'experiment':p['experiment'],'sha256':checkpoint_hash,
            'model_hash':checkpoint_hash,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip(),
            'environment_version':'manufacturing_v2_curriculum_finite_v1','curriculum_stage':stage,
            'observation_schema_version':env.schema_version,'observation_contract':env.observation_contract(),
            'action_schema':{'version':'grid_five_v1','actions':['up','down','left','right','stay']},
            'reward_configuration':p['reward'],'reward_variant':p['reward']['version'],
            'training_seed':seed,'scenario_generator_version':GENERATOR_VERSION,
            'bank_manifest_sha256':p['bank_manifest_sha256'],'configuration_hash':digest,'protocol_sha256':digest,
            'dependency_lock_sha256':sha256(ROOT/'requirements.lock.txt'),'actual_training_timesteps':collected,
            'initialization_checkpoint_hash':None,'initialization':'fresh SB3 orthogonal initialization',
            'hardware':{'device':'cpu','threads':1,'platform':platform.system(),'architecture':platform.machine()},
            'training_duration_seconds':training_seconds,'validation_checkpoint_selection':p['checkpoint_selection'],
            'validation':evaluation['aggregate'],'eligible_for_selection':collected>0,'fallback_allowed':False,
            'source_hashes':p['source_hashes']}
        exclusive(path.with_suffix('.manifest.json'),manifest);env.close()
        print(json.dumps({'experiment':p['experiment'],'seed':seed,'collected':collected,
                          'success':entry['evaluation']['success_rate'],'collisions':entry['evaluation']['mean_collisions']}),flush=True)
        return entry,evaluation
    try:
        checkpoint()
        while model.num_timesteps<maximum:
            segment=min(p['validation_interval'],maximum-model.num_timesteps)
            if segment%512:raise PermissionError('Non-rollout segment')
            callback.segment_start=time.perf_counter();cpu_start=time.process_time()
            model.learn(total_timesteps=segment,callback=callback,reset_num_timesteps=model.num_timesteps==0,
                        log_interval=1,progress_bar=False)
            training_seconds+=time.perf_counter()-callback.segment_start;training_cpu+=time.process_time()-cpu_start
            callback.completed_seconds=training_seconds;callback.segment_start=None
            program.progress(row['run_id'],int(model.num_timesteps),training_seconds)
            model.logger.dump(step=model.num_timesteps)
            if not all(torch.isfinite(param).all() for param in model.policy.parameters()):raise FloatingPointError('Nonfinite weights')
            entry,evaluation=checkpoint()
            if best is None or selection_key(evaluation,entry['collected'])>best[0]:best=(selection_key(evaluation,entry['collected']),entry)
            exclusive(directory/f'diagnostics_{model.num_timesteps:06d}.json',{
                'collected':int(model.num_timesteps),'actions':callback.actions.tolist(),'collisions':callback.collisions,
                'pickups':callback.pickups,'goal_distance_progress':callback.progress,'training_seconds':training_seconds,
                'training_cpu_seconds':training_cpu,'throughput':model.num_timesteps/max(training_seconds,1e-9),
                'peak_process_bytes':memory_bytes(),'last_optimization':logger.last_train,'gradient_norms':gradients})
            recent=[e['evaluation'] for e in evaluations[-2:]]
            if model.num_timesteps>=8192 and all(e['success_rate']==0 and
                    (e['stay_fraction']>=.98 or e['collision_rate_per_action']>=.8) for e in recent):break
        result={'experiment':p['experiment'],'stage':stage,'training_seed':seed,'run_id':row['run_id'],
            'directory':directory.relative_to(ROOT).as_posix(),'protocol_sha256':digest,
            'actual_collected':int(model.num_timesteps),'reserved':maximum,'evaluations':evaluations,
            'selected_checkpoint':best[1]['checkpoint'],'selected_sha256':best[1]['sha256'],
            'selected_validation':best[1]['evaluation'],'selected_at_collected':best[1]['collected'],
            'training_wall_seconds':training_seconds,'training_cpu_seconds':training_cpu,
            'total_run_wall_seconds':time.perf_counter()-started,'total_run_cpu_seconds':time.process_time()-cpu,
            'peak_process_bytes':memory_bytes(),'stop_reason':'predefined_extreme_degeneracy' if model.num_timesteps<maximum else 'timestep_cap',
            'passed_threshold':best[1]['evaluation']['success_rate']>=p['success_threshold'],
            'episodes_logged':len(callback.episode_statistics),'continuation':'fresh reproducible run',
            'final_held_out_episodes':0}
        exclusive(directory/'episodes.json',callback.episode_statistics)
        exclusive(directory/'external_reward_episodes.json',callback.reward_rows)
        exclusive(directory/'run_manifest.json',result)
        program.finish(row,result);return result
    except BaseException as error:
        # A deliberate stop occurs before collection, after the preceding PPO update.
        # Emergency interruptions may occur mid-rollout. Neither is advertised as bitwise resumable.
        elapsed=callback.elapsed();model.save(directory/'interrupted_checkpoint.zip')
        torch.save({'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
                    'torch_rng':torch.get_rng_state()},directory/'interrupted_rng.pt')
        exclusive(directory/'INTERRUPTED.json',{'actual_collected':int(model.num_timesteps),'error':repr(error),
            'continuation':'approximate checkpoint continuation only; environment/rollout state not restored',
            'safe_boundary':isinstance(error,BoundaryStop),'automatic_retry_authorized':False})
        program.progress(row['run_id'],int(model.num_timesteps),elapsed,'interrupted')
        raise
    finally:
        for handle in handles:handle.remove()
        vector.close()

def launch(path,digest):
    if sys.version_info[:2]!=(3,10):raise RuntimeError('Use supported Python 3.10 CPU runtime')
    p=validate(path,digest);check_preservation()
    if subprocess.run(['git','diff','--quiet','HEAD','--','src','experiments'],cwd=ROOT).returncode:
        raise PermissionError('Commit implementation before training')
    if subprocess.check_output(['git','ls-files','--others','--exclude-standard','--','src','experiments'],cwd=ROOT).strip():
        raise PermissionError('Untracked implementation')
    lock=ROOT/'runs/combined/TRAINING.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('x') as handle:
        handle.write(json.dumps({'pid':os.getpid(),'protocol_sha256':digest}));handle.flush()
        try:
            torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
            program=Program();results=[]
            for seed in p['training_seeds']:
                existing=[r for r in read(REPORT/'EXPERIMENT_REGISTRY.json').get('runs',[])
                          if r['experiment']==p['experiment'] and r['training_seed']==seed]
                if existing:
                    result=existing[0]
                    if result['protocol_sha256']!=digest:raise PermissionError('Completed protocol mismatch')
                    if sha256(ROOT/result['selected_checkpoint'])!=result['selected_sha256']:raise PermissionError('Completed checkpoint mismatch')
                else:result=train_one(p,digest,program,seed)
                results.append(result)
            check_preservation()
            return results
        finally:
            # Windows requires closing before unlink. Cleanup is outside this context.
            pass

def main(path,digest):
    try:return launch(path,digest)
    finally:
        lock=ROOT/'runs/combined/TRAINING.lock'
        if lock.exists():
            data=read(lock)
            if data['pid']==os.getpid():lock.unlink()
