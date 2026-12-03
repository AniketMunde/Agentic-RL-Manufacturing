"""A finite, preregistered CPU pilot; never invoked by import or default commands."""
from __future__ import annotations
import ctypes
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import Logger, KVWriter
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from ..train import RewardTrackerCallback
from .curriculum import CurriculumEnv, TrainingAdapter, GENERATOR_VERSION, STAGES
from .evaluation import evaluate_policy, load_bank
from .protocol import ROOT, AUTHORIZATION, BudgetLedger, sha256, validate_protocol


def dump(path, data):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(data,stream,indent=2,allow_nan=False)


def memory_bytes():
    if os.name != 'nt':
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    class Counters(ctypes.Structure):
        _fields_ = [('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong)]+[
            (name,ctypes.c_size_t) for name in ['PeakWorkingSetSize','WorkingSetSize',
             'QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage',
             'QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
    counters= Counters()
    counters.cb=ctypes.sizeof(counters)
    get_process=ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype=ctypes.c_void_p
    get_memory=ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes=[ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong]
    get_memory.restype=ctypes.c_int
    handle=get_process()
    if not get_memory(handle,ctypes.byref(counters),counters.cb):
        raise OSError('Could not read Windows process memory')
    return int(counters.PeakWorkingSetSize)


class JsonLogger(KVWriter):
    def __init__(self, path):
        self.path, self.last_train = Path(path), {}

    def write(self, key_values, key_excluded, step=0):
        values = {k:float(v) if isinstance(v,(int,float,np.number)) else str(v) for k,v in key_values.items()}
        undefined=[k for k,v in values.items() if isinstance(v,float) and not math.isfinite(v)]
        for key in undefined:
            if key != 'train/explained_variance':
                raise FloatingPointError('Nonfinite optimization diagnostic: '+key)
            values[key]=None  # Undefined on a constant-return batch, not silently treated as zero.
        if undefined:
            values['undefined_metrics']=undefined
        self.last_train.update({k:v for k,v in values.items() if k.startswith('train/')})
        with self.path.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps({'global_timestep':step,**values},allow_nan=False)+'\n')

    def close(self):
        pass


class Diagnostics(RewardTrackerCallback):
    def __init__(self, maximum, start, max_seconds, memory_limit):
        super().__init__()
        self.maximum, self.start = maximum, start
        self.max_seconds, self.memory_limit = max_seconds, memory_limit
        self.actions = np.zeros(5,dtype=int)
        self.progress = self.collisions = self.pickups = 0
        self.sample_neg_log_probability = []
        self.stop_reason = None

    def _on_step(self):
        if self.num_timesteps > self.maximum:
            raise RuntimeError('Collected transition cap exceeded')
        if not np.isfinite(self.locals['rewards']).all():
            self.stop_reason='nonfinite_reward'
            return False
        for key,value in self.locals['new_obs'].items():
            if not np.isfinite(value).all():
                self.stop_reason='nonfinite_observation:'+key
                return False
        super()._on_step()
        self.actions += np.bincount(np.asarray(self.locals['actions']).reshape(-1),minlength=5)
        for info in self.locals['infos']:
            self.progress += info['goal_distance_progress']
            self.collisions += int(info['collision'])
            self.pickups += int(info['pickup_event'])
        self.sample_neg_log_probability.append(float(-self.locals['log_probs'].detach().mean()))
        if time.perf_counter()-self.start > self.max_seconds:
            self.stop_reason='wall_clock_limit'
        if self.num_timesteps % 512 == 0 and memory_bytes() > self.memory_limit:
            self.stop_reason='peak_memory_limit'
        return self.stop_reason is None


def make_vector(stage, seed, settings):
    factories=[]
    for rank in range(settings['n_envs']):
        def factory(rank=rank):
            return Monitor(TrainingAdapter(CurriculumEnv(stage,stream_seed=seed+rank),
                          gamma=settings['gamma']),info_keywords=('tasks_completed','success','termination_reason'))
        factories.append(factory)
    vector=DummyVecEnv(factories)
    vector.seed(seed)
    return vector


def build_model(vector, seed, settings):
    return PPO('MultiInputPolicy',vector,device='cpu',seed=seed,verbose=0,
        learning_rate=settings['learning_rate'],n_steps=settings['n_steps'],batch_size=settings['batch_size'],
        n_epochs=settings['n_epochs'],gamma=settings['gamma'],gae_lambda=settings['gae_lambda'],
        ent_coef=settings['ent_coef'],clip_range=settings['clip_range'],vf_coef=settings['vf_coef'],
        max_grad_norm=settings['max_grad_norm'],target_kl=settings['target_kl'])


def inspect_model(model):
    observation = model.get_env().reset()
    tensor,_ = model.policy.obs_to_tensor(observation)
    features=model.policy.extract_features(tensor)
    distribution=model.policy.get_distribution(tensor)
    values=model.policy.predict_values(tensor)
    actions=distribution.get_actions(deterministic=False)
    loss=values.square().mean()+distribution.log_prob(actions).mean()
    model.policy.zero_grad()
    loss.backward()
    norms={name:float(param.grad.norm()) for name,param in model.policy.named_parameters() if param.grad is not None}
    assert norms and all(math.isfinite(v) for v in norms.values())
    assert any(v>0 for k,v in norms.items() if 'policy_net' in k)
    assert any(v>0 for k,v in norms.items() if 'value_net' in k)
    model.policy.zero_grad()
    return {'parameters':sum(p.numel() for p in model.policy.parameters()),'policy':str(model.policy),
            'feature_dimensions':model.policy.features_dim,'feature_batch_shape':list(features.shape),
            'preprocessed_shapes':{k:list(v.shape) for k,v in tensor.items()},
            'extractors':{k:type(v).__name__ for k,v in model.policy.features_extractor.extractors.items()},
            'initial_action_probabilities':distribution.distribution.probs.detach().cpu().tolist(),
            'gradient_norms_backward_only_no_optimizer_step':norms,
            'finite_values':bool(torch.isfinite(values).all()),'initialization':'SB3 orthogonal default, Adam eps=1e-5',
            'num_timesteps_before_training':model.num_timesteps,
            'terminal_handling':'Observed finite budget is absorbing in TrainingAdapter; no time-limit bootstrap'}


def selection_key(evaluation, collected):
    a=evaluation['aggregate']
    return (a['success_rate'],a['completion_rate'],-a['mean_collisions'],-a['mean_steps_all'],-collected)


def train_one(protocol, protocol_hash, ledger, campaign, stage, seed, *, parent=None):
    maximum=protocol['stage_budgets'][str(stage)]
    run_id=ledger.reserve(stage=stage,seed=seed,transitions=maximum,stage1_passed=parent is not None)
    directory=campaign/f'stage{stage}_seed{seed}_{run_id}'
    directory.mkdir(exist_ok=False)
    settings=protocol['ppo']
    vector=make_vector(stage,seed,settings)
    started=time.perf_counter()
    start_cpu=time.process_time()
    model=(PPO.load(ROOT/parent['selected_checkpoint'],env=vector,device='cpu',seed=seed)
           if parent else build_model(vector,seed,settings))
    model.num_timesteps=0
    inspection=inspect_model(model)
    dump(directory/'model_inspection.json',inspection)
    logger=JsonLogger(directory/'optimization.jsonl')
    model.set_logger(Logger(str(directory),[logger]))
    callback=Diagnostics(maximum,started,protocol['max_seconds_per_run'],protocol['max_peak_process_bytes'])
    validation=load_bank(ROOT/'scenarios/phase2_v1',stage,'validation')
    evaluations=[]
    training_seconds=training_cpu=0.
    best=None
    gradients={}
    def hook(name):
        def record(gradient):
            norm=float(gradient.norm())
            if not math.isfinite(norm):
                raise FloatingPointError('Nonfinite gradient: '+name)
            gradients[name]=norm
        return record
    handles=[param.register_hook(hook(name)) for name,param in model.policy.named_parameters()]
    def checkpoint():
        collected=int(model.num_timesteps)
        path=directory/f'checkpoint_{collected:06d}.zip'
        if path.exists():
            raise FileExistsError(path)
        model.save(path)
        digest=sha256(path)
        evaluation=evaluate_policy(stage,validation,'ppo',model=model,checkpoint_hash=digest,
            output=directory/f'validation_{collected:06d}.json')
        a=evaluation['aggregate']
        entry={'collected':collected,'checkpoint':path.relative_to(ROOT).as_posix(),
               'sha256':digest,'evaluation':a}
        evaluations.append(entry)
        env=CurriculumEnv(stage,fixed_scenario=validation[0])
        manifest={'sha256':digest,'model_hash':digest,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip(),
            'observation_schema_version':env.schema_version,'observation_contract':env.observation_contract(),
            'environment_version':'manufacturing_v2_curriculum_finite_v1','curriculum_stage':stage,
            'reward_variant':protocol['reward_variant'],'training_seed':seed,'scenario_generator_version':GENERATOR_VERSION,
            'configuration_hash':protocol_hash,'protocol_sha256':protocol_hash,
            'dependency_lock_sha256':sha256(ROOT/'requirements.lock.txt'),'actual_training_timesteps':collected,
            'parent_checkpoint':parent['selected_checkpoint'] if parent else None,
            'parent_training_timesteps':parent['actual_collected'] if parent else 0,
            'hardware':{'device':'cpu','torch_threads':torch.get_num_threads(),'logical_cpus':os.cpu_count(),
                        'platform':platform.platform(),'processor':platform.processor()},
            'training_duration_seconds':training_seconds,'run_elapsed_seconds':time.perf_counter()-started,
            'validation_checkpoint_selection':protocol['checkpoint_selection'],
            'validation':a,'eligible_for_selection':collected>0,
            'source_hashes':protocol['source_hashes'],'fallback_allowed':False}
        dump(path.with_suffix('.manifest.json'),manifest)
        env.close()
        print(json.dumps({'stage':stage,'seed':seed,'collected':collected,'success':a['success_rate'],
                          'stay_fraction':a['stay_fraction'],'collisions':a['mean_collisions']}),flush=True)
        return entry,evaluation
    try:
        checkpoint()
        for target in range(protocol['validation_interval'],maximum+1,protocol['validation_interval']):
            if model.num_timesteps+protocol['validation_interval'] > maximum:
                raise PermissionError('Next learning segment would exceed the run cap')
            segment_start=time.perf_counter();cpu_start=time.process_time()
            model.learn(total_timesteps=protocol['validation_interval'],callback=callback,
                        reset_num_timesteps=(model.num_timesteps==0),log_interval=1,progress_bar=False)
            training_seconds += time.perf_counter()-segment_start
            training_cpu += time.process_time()-cpu_start
            model.logger.dump(step=model.num_timesteps)
            if not all(torch.isfinite(p).all() for p in model.policy.parameters()):
                raise FloatingPointError('Nonfinite policy parameters')
            entry,evaluation=checkpoint()
            if best is None or selection_key(evaluation,entry['collected'])>best[0]:
                best=(selection_key(evaluation,entry['collected']),entry)
            diagnostics={'collected':int(model.num_timesteps),'actions':callback.actions.tolist(),
                'stay_fraction':int(callback.actions[4])/max(1,int(callback.actions.sum())),
                'collisions':callback.collisions,'goal_distance_progress':callback.progress,'pickups':callback.pickups,
                'sample_negative_log_probability':float(np.mean(callback.sample_neg_log_probability)),
                'training_seconds':training_seconds,'training_cpu_seconds':training_cpu,
                'throughput_transitions_per_second':model.num_timesteps/max(1e-9,training_seconds),
                'peak_process_bytes':memory_bytes(),'last_optimization':logger.last_train,'gradient_norms':dict(gradients)}
            dump(directory/f'diagnostics_{model.num_timesteps:06d}.json',diagnostics)
            if callback.stop_reason:
                break
            recent=[r['evaluation'] for r in evaluations[-2:]]
            if model.num_timesteps>=8192 and all(r['success_rate']==0 and
                    (r['stay_fraction']>=.98 or r['collision_rate_per_action']>=.8) for r in recent):
                callback.stop_reason='two_validation_windows_extreme_stationarity_or_collisions'
                break
            if time.perf_counter()-started>protocol['max_seconds_per_run']:
                callback.stop_reason='wall_clock_limit'
                break
        result={'stage':stage,'training_seed':seed,'run_id':run_id,'directory':directory.relative_to(ROOT).as_posix(),
                'actual_collected':int(model.num_timesteps),'reserved':maximum,
                'selected_checkpoint':best[1]['checkpoint'] if best else None,
                'selected_sha256':best[1]['sha256'] if best else None,
                'selected_validation':best[1]['evaluation'] if best else None,
                'selected_at_collected':best[1]['collected'] if best else None,
                'initial_validation':evaluations[0]['evaluation'],'evaluations':evaluations,
                'training_wall_seconds':training_seconds,'training_cpu_seconds':training_cpu,
                'total_run_wall_seconds':time.perf_counter()-started,'total_run_cpu_seconds':time.process_time()-start_cpu,
                'peak_process_bytes':memory_bytes(),'stop_reason':callback.stop_reason or 'preregistered_timestep_cap',
                'passed_threshold':bool(best and best[1]['evaluation']['success_rate']>=STAGES[stage].threshold),
                'episodes_logged':len(callback.episode_statistics)}
        dump(directory/'episodes.json',callback.episode_statistics)
        dump(directory/'run_manifest.json',result)
        ledger.finish(run_id,result['actual_collected'])
        return result
    finally:
        for handle in handles:
            handle.remove()
        vector.close()


def launch(protocol_path, expected_hash, authorization):
    protocol=validate_protocol(protocol_path,expected_hash,authorization)
    if sys.version_info[:2] != (3,10):
        raise RuntimeError('The supported pilot runtime is Python 3.10 CPU')
    if subprocess.run(['git','diff','--quiet','HEAD','--','src','experiments'],cwd=ROOT).returncode:
        raise PermissionError('Commit the reviewed training implementation before training')
    untracked=subprocess.check_output(['git','ls-files','--others','--exclude-standard','--','src','experiments'],cwd=ROOT)
    if untracked.strip():
        raise PermissionError('Untracked training source must be reviewed and committed')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    campaign=(ROOT/protocol['campaign_directory']).resolve()
    if not campaign.is_relative_to((ROOT/'runs/phase2').resolve()):
        raise PermissionError('Pilot outputs must stay in runs/phase2')
    ledger=BudgetLedger(campaign,expected_hash)
    dump(campaign/'frozen_protocol.json',protocol)
    started=time.perf_counter()
    runs=[]
    for seed in protocol['training_seeds']:
        if time.perf_counter()-started > protocol['max_campaign_seconds']:
            break
        runs.append(train_one(protocol,expected_hash,ledger,campaign,1,seed))
    stage1_passed=len(runs)==3 and all(r['passed_threshold'] for r in runs)
    if stage1_passed:
        parents=list(runs)
        for parent in parents:
            if time.perf_counter()-started > protocol['max_campaign_seconds']:
                break
            runs.append(train_one(protocol,expected_hash,ledger,campaign,2,parent['training_seed'],parent=parent))
    result={'protocol_sha256':expected_hash,'runs':runs,'actual_collected':sum(r['actual_collected'] for r in runs),
            'stage1_passed_all_seeds':stage1_passed,'stage2_attempted':any(r['stage']==2 for r in runs),
            'wall_seconds':time.perf_counter()-started,'final_test_rollouts':0,'world_model_implemented':False}
    dump(campaign/'campaign_result.json',result)
    print(json.dumps({'finished':True,'actual_collected':result['actual_collected'],'stage1_passed':stage1_passed}),flush=True)
    return result
