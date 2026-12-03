"""Fresh matched Phase2D learning; explicit caps, diagnostics and no heuristic stop."""
from collections import Counter
from contextlib import contextmanager
import io,json,math,os,random,subprocess,sys,time,zipfile
from pathlib import Path
from uuid import uuid4
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import Logger
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from ..phase2.curriculum import CurriculumEnv,STAGES
from ..phase2.pilot import build_model,inspect_model,Diagnostics,JsonLogger,memory_bytes
from ..phase2.evaluation import evaluate_policy,aggregate
from ..combined.research import run_policy,inspect_policy
from ..combined.control import read,exclusive,atomic
from ..phase2.protocol import ROOT,sha256
from .protocol import REPORT,Journal,PER_SEED,validate,preservation,selection_key
from .banks import load_family
from .features import GoalRelativeExtractor,SpatialExtractor
from .rewards import Phase2DReward

class BoundaryStop(RuntimeError):pass

@contextmanager
def isolated_rng():
    python=random.getstate();numpy=np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        try:yield
        finally:random.setstate(python);np.random.set_state(numpy)

def same(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b

def compare_reference(model,path):
    with zipfile.ZipFile(path) as archive,isolated_rng():
        policy=torch.load(io.BytesIO(archive.read('policy.pth')),map_location='cpu',weights_only=True)
        optimizer=torch.load(io.BytesIO(archive.read('policy.optimizer.pth')),map_location='cpu',weights_only=True)
        assert same(model.policy.state_dict(),policy),'Matched reference policy tensors diverged'
        assert same(model.policy.optimizer.state_dict(),optimizer),'Matched reference optimizer diverged'

def make_vector(stage,seed,settings,architecture):
    factories=[]
    for rank in range(4):
        def factory(rank=rank):
            return Monitor(Phase2DReward(CurriculumEnv(stage,stream_seed=seed+rank),architecture=='D',settings['gamma']),
                info_keywords=('tasks_completed','success','termination_reason'))
        factories.append(factory)
    vector=DummyVecEnv(factories);vector.seed(seed);return vector

def construct(vector,seed,settings,architecture):
    if architecture in ('A','D'):return build_model(vector,seed,settings)
    kwargs={key:settings[key] for key in ('learning_rate','n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef',
        'clip_range','vf_coef','max_grad_norm','target_kl')}
    return PPO('MultiInputPolicy',vector,device='cpu',seed=seed,verbose=0,**kwargs,
        policy_kwargs={'features_extractor_class':GoalRelativeExtractor if architecture=='B' else SpatialExtractor})

def inspect_initial(model,architecture):
    if architecture in ('A','D'):return inspect_model(model)
    observation=model.get_env().reset();tensor,_=model.policy.obs_to_tensor(observation)
    features=model.policy.extract_features(tensor);distribution=model.policy.get_distribution(tensor)
    value=model.policy.predict_values(tensor);actions=distribution.get_actions(deterministic=False)
    model.policy.zero_grad();(value.square().mean()+distribution.log_prob(actions).mean()).backward()
    gradients={name:float(p.grad.norm()) for name,p in model.policy.named_parameters() if p.grad is not None}
    assert all(math.isfinite(v) for v in gradients.values());model.policy.zero_grad()
    return {'parameters':sum(p.numel() for p in model.policy.parameters()),'feature_dimensions':features.shape[1],
        'feature_shape':list(features.shape),'gradient_norms_backward_only':gradients,'architecture':architecture,'training_steps':0}

class TrainingDiagnostics(Diagnostics):
    def __init__(self,maximum,journal,row):
        super().__init__(maximum,time.perf_counter(),float('inf'),2**63)
        self.journal,self.row=journal,row;self.wall=self.cpu=0.;self.segment_wall=self.segment_cpu=None
        self.evaluated=0;self.unique=set();self.goals=Counter();self.positions=Counter();self.adjacency=0;self.gap_crossings=0
        self.goal_hits=0;self.deliveries=0;self.last_sides=[None]*4;self.entropies=[];self.values=[]
        self.argmax=np.zeros(5,dtype=np.int64);self.probability_sum=np.zeros(5);self.probability_states=0
    def elapsed(self):return self.wall+(time.perf_counter()-self.segment_wall if self.segment_wall is not None else 0.)
    def elapsed_cpu(self):return self.cpu+(time.process_time()-self.segment_cpu if self.segment_cpu is not None else 0.)
    def _on_rollout_start(self):
        self.journal.progress(self.row['run_id'],int(self.model.num_timesteps),self.elapsed(),self.elapsed_cpu(),self.evaluated)
        if (ROOT/'runs/phase2d/STOP').exists() or read(self.journal.root/'RESOURCE_BUDGET_LEDGER.json')['learning_wall_seconds']>=43200:
            raise BoundaryStop('Explicit stop or aggregate learning wall cap at rollout boundary')
    def _on_step(self):
        if not super()._on_step():raise FloatingPointError(self.stop_reason)
        with torch.no_grad():
            dist=self.model.policy.get_distribution(self.locals['obs_tensor'])
            probs=dist.distribution.probs.detach().cpu().numpy();entropy=dist.entropy().detach().cpu().numpy()
        self.entropies.extend(map(float,entropy));self.values.extend(map(float,self.locals['values'].detach().cpu().numpy().reshape(-1)))
        self.probability_sum+=probs.sum(axis=0);self.probability_states+=len(probs)
        self.argmax+=np.bincount(probs.argmax(axis=1),minlength=5)
        grids=self.locals['obs_tensor']['grid'].detach().cpu().numpy()
        contexts=self.locals['obs_tensor']['context'].detach().cpu().numpy()
        for slot,(grid,context,info,done) in enumerate(zip(grids,contexts,self.locals['infos'],self.locals['dones'])):
            robot=tuple(np.argwhere(grid[:,:,3]>.5)[0]);goal=tuple(np.argwhere(grid[:,:,6]>.5)[0])
            walls=tuple(tuple(p) for p in np.argwhere(grid[:,:,0]>.5))
            self.unique.add((walls,robot,goal,bool(context[0])))
            self.positions[str(robot)]+=1;self.goals[str(goal)]+=1
            self.adjacency+=int(any(abs(r-robot[0])+abs(c-robot[1])==1 for r,c in walls))
            self.goal_hits+=int(info['goal_distance_after']==0)
            self.deliveries+=int(info['reward_components']['delivery']>0)
            if walls and len({r for r,c in walls})==1:
                wall_row=walls[0][0];side=int(np.sign(info['robot_position'][0]-wall_row))
                previous=self.last_sides[slot]
                if side and previous is not None and side!=previous:self.gap_crossings+=1
                if side:self.last_sides[slot]=side
            if done:self.last_sides[slot]=None
        return True
    def summary(self):
        return {'sampled_actions':self.actions.tolist(),'deterministic_argmax_actions_on_training_states':self.argmax.tolist(),
            'mean_action_probabilities':(self.probability_sum/max(1,self.probability_states)).tolist(),
            'mean_entropy':float(np.mean(self.entropies)),'mean_critic':float(np.mean(self.values)),
            'unique_states_excluding_time':len(self.unique),'state_definition':'static mask, robot, active goal, carrying; budget excluded',
            'robot_visitation':dict(self.positions),'goal_visitation':dict(self.goals),'obstacle_adjacent_samples':self.adjacency,
            'goal_hits':self.goal_hits,'pickups':self.pickups,'deliveries':self.deliveries,'wall_gap_traversals':self.gap_crossings,
            'collision_attempts':self.collisions,'training_episodes':len(self.episode_statistics),
            'training_success_rate':float(np.mean([r['success'] for r in self.episode_statistics])) if self.episode_statistics else None}

def evaluate(model,stage,family,path,checkpoint_hash):
    scenarios=load_family(family,stage)
    with isolated_rng():
        deterministic=evaluate_policy(stage,scenarios,'ppo',model=model,checkpoint_hash=checkpoint_hash)
        rows=[]
        for scenario in scenarios:
            row,_,_=run_policy(model,scenario,stage=stage,deterministic=False,inference_seed=7301+scenario.seed*17,checkpoint_hash=checkpoint_hash)
            rows.append(row)
        stochastic={'aggregate':aggregate(rows),'episodes':rows,'inference_seed_formula':'7301 + scenario.seed * 17'}
    result={'deterministic':deterministic,'stochastic':stochastic}
    exclusive(path,result)
    count=sum(r['steps'] for r in deterministic['episodes'])+sum(r['steps'] for r in rows)
    return result,count

def train_one(p,digest,arm,seed,journal):
    registry=read(REPORT/'EXPERIMENT_REGISTRY.json')
    stage=3 if arm in 'ABCD' else int(arm[-1]);architecture=arm if stage==3 else registry['accepted_stage3_arm']
    maximum=PER_SEED[arm];directory=ROOT/'runs/phase2d'/f'{arm}_seed{seed}_{uuid4().hex}'
    row=journal.reserve(arm,seed,digest,directory.relative_to(ROOT).as_posix());directory.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();cpu_start=time.process_time()
    exclusive(directory/'frozen_protocol.json',p)
    vector=make_vector(stage,seed,p['ppo'],architecture);model=construct(vector,seed,p['ppo'],architecture)
    inspection=inspect_initial(model,architecture);exclusive(directory/'model_inspection.json',inspection)
    callback=TrainingDiagnostics(maximum,journal,row)
    logger=JsonLogger(directory/'optimization.jsonl');model.set_logger(Logger(str(directory),[logger]))
    best=None;evaluations=[];comparisons=[];gradients={}
    def hook(name):
        def record(gradient):
            norm=float(gradient.norm())
            if not math.isfinite(norm):raise FloatingPointError('Nonfinite gradient: '+name)
            gradients[name]=norm
        return record
    handles=[param.register_hook(hook(name)) for name,param in model.policy.named_parameters()]
    families=('id','cross','debug') if stage==3 else ('cross','debug')
    def checkpoint():
        nonlocal best
        collected=int(model.num_timesteps);path=directory/f'checkpoint_{collected:06d}.zip'
        if path.exists():raise FileExistsError(path)
        model.save(path);model_hash=sha256(path)
        if arm=='A' and collected in (0,4096,8192):
            old=ROOT/p['reference_stage3_directories'][str(seed)]/f'checkpoint_{collected:06d}.zip'
            compare_reference(model,old);comparisons.append({'collected':collected,'policy_and_optimizer_tensors_identical':True})
        primary={};family_data={}
        for family in families:
            evaluated,count=evaluate(model,stage,family,directory/f'{family}_{collected:06d}.json',model_hash)
            callback.evaluated+=count;family_data[family]=evaluated['deterministic']['aggregate']
            if family!='debug':primary[family]=evaluated['deterministic']
        entry={'collected':collected,'checkpoint':path.relative_to(ROOT).as_posix(),'sha256':model_hash,'families':family_data}
        evaluations.append(entry)
        if collected and (best is None or selection_key(primary,collected)>best[0]):best=(selection_key(primary,collected),entry)
        example=load_family('cross',stage)[0];env=CurriculumEnv(stage,fixed_scenario=example)
        manifest={'experiment_id':row['run_id'],'experiment':'phase2d_'+arm,'arm':arm,'architecture_arm':architecture,
            'sha256':model_hash,'model_hash':model_hash,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip(),
            'environment_version':'manufacturing_v2_curriculum_finite_v1','curriculum_stage':stage,
            'observation_schema_version':env.schema_version,'observation_contract':env.observation_contract(),
            'feature_contract':p['arms'][architecture]['feature_contract'],'reward_configuration':p['arms'][architecture]['reward'],
            'action_schema':'grid_actions_v1','training_seed':seed,'scenario_generator_version':'phase2_curriculum_v1',
            'bank_manifest_sha256':p['bank_manifest_sha256'],'protocol_sha256':digest,'configuration_hash':digest,
            'dependency_lock_sha256':sha256(ROOT/'requirements.lock.txt'),'actual_training_timesteps':collected,
            'initialization':'fresh matched seed; no parent checkpoint','initialization_checkpoint_sha256':None,
            'training_duration_seconds':callback.wall,'hardware':{'device':'cpu','torch_threads':1},
            'checkpoint_selection':p['checkpoint_selection'],'source_hashes':p['source_hashes'],
            'fallback_allowed':False,'eligible_for_selection':bool(collected),'validation_families':family_data,
            'parameters':inspection['parameters'],'features':inspection.get('feature_dimensions')}
        exclusive(path.with_suffix('.manifest.json'),manifest);env.close()
        journal.progress(row['run_id'],collected,callback.wall,callback.cpu,callback.evaluated)
        print(json.dumps({'arm':arm,'seed':seed,'collected':collected,'families':{k:v['success_rate'] for k,v in family_data.items()}}),flush=True)
    schedule=sorted(set([0,maximum,*range(4096,maximum+1,4096),*([49664] if maximum>=49664 else [])]))
    try:
        checkpoint()
        for target in schedule[1:]:
            segment=target-model.num_timesteps
            if segment%512 or target>maximum:raise PermissionError('Rollout/budget mismatch')
            callback.segment_wall=time.perf_counter();callback.segment_cpu=time.process_time()
            model.learn(total_timesteps=segment,callback=callback,reset_num_timesteps=model.num_timesteps==0,log_interval=1,progress_bar=False)
            callback.wall+=time.perf_counter()-callback.segment_wall;callback.cpu+=time.process_time()-callback.segment_cpu
            callback.segment_wall=callback.segment_cpu=None
            if not all(torch.isfinite(param).all() for param in model.policy.parameters()):raise FloatingPointError('Nonfinite parameters')
            model.logger.dump(step=model.num_timesteps)
            exclusive(directory/f'diagnostics_{model.num_timesteps:06d}.json',{**callback.summary(),
                'collected':int(model.num_timesteps),'learning_wall_seconds':callback.wall,'learning_cpu_seconds':callback.cpu,
                'throughput':model.num_timesteps/max(callback.wall,1e-9),'peak_process_bytes':memory_bytes(),
                'last_optimization':logger.last_train,'gradient_norms':dict(gradients)})
            checkpoint()
        result={'arm':arm,'architecture_arm':architecture,'stage':stage,'training_seed':seed,'run_id':row['run_id'],
            'directory':directory.relative_to(ROOT).as_posix(),'protocol_sha256':digest,'actual_collected':int(model.num_timesteps),
            'selected_checkpoint':best[1]['checkpoint'],'selected_sha256':best[1]['sha256'],'selected_at':best[1]['collected'],
            'selected_families':best[1]['families'],'evaluations':evaluations,'reference_comparisons':comparisons,
            'learning_wall_seconds':callback.wall,'learning_cpu_seconds':callback.cpu,'evaluation_transitions':callback.evaluated,
            'total_experiment_wall_seconds':time.perf_counter()-started,'total_experiment_cpu_seconds':time.process_time()-cpu_start,
            'peak_process_bytes':memory_bytes(),'checkpoint_storage_bytes':sum(x.stat().st_size for x in directory.glob('*.zip')),
            'parameters':inspection['parameters'],'features':inspection.get('feature_dimensions'),'training_diagnostics':callback.summary(),
            'stop_reason':'complete_frozen_budget','continuation':'fresh reproducible run','held_out_rollouts':0}
        exclusive(directory/'episodes.json',callback.episode_statistics);exclusive(directory/'run_manifest.json',result)
        journal.finish(row,result);return result
    except BaseException as error:
        model.save(directory/'interrupted_checkpoint.zip')
        torch.save({'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state()},directory/'interrupted_rng.pt')
        exclusive(directory/'INTERRUPTED.json',{'collected':int(model.num_timesteps),'error_type':type(error).__name__,
            'safe_boundary':isinstance(error,BoundaryStop),'continuation':'approximate only; environment/rollout state not fully restored','automatic_retry':False})
        journal.progress(row['run_id'],int(model.num_timesteps),callback.elapsed(),callback.elapsed_cpu(),callback.evaluated,'interrupted')
        raise
    finally:
        for handle in handles:handle.remove()
        vector.close()

def launch(path,digest,arm):
    if sys.version_info[:2]!=(3,10):raise RuntimeError('Use supported Python3.10 CPU')
    p=validate(path,digest)
    if subprocess.run(['git','diff','--quiet','HEAD','--','src','experiments'],cwd=ROOT).returncode:
        raise PermissionError('Commit implementation before training')
    if subprocess.check_output(['git','ls-files','--others','--exclude-standard','--','src','experiments'],cwd=ROOT).strip():
        raise PermissionError('Untracked implementation must be reviewed/committed')
    lock=ROOT/'runs/phase2d/TRAINING.lock';lock.parent.mkdir(exist_ok=True,parents=True)
    with lock.open('x') as handle:
        handle.write(json.dumps({'pid':os.getpid(),'arm':arm}));handle.flush()
        try:
            torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
            journal=Journal();results=[]
            for seed in (101,202,303):
                existing=[r for r in read(REPORT/'EXPERIMENT_REGISTRY.json')['runs'] if r['arm']==arm and r['training_seed']==seed]
                if existing:
                    result=existing[0]
                    if result['protocol_sha256']!=digest or sha256(ROOT/result['selected_checkpoint'])!=result['selected_sha256']:
                        raise PermissionError('Completed run mismatch')
                else:result=train_one(p,digest,arm,seed,journal)
                results.append(result)
            preservation();return results
        finally:pass

def main(path,digest,arm):
    try:return launch(path,digest,arm)
    finally:
        lock=ROOT/'runs/phase2d/TRAINING.lock'
        if lock.exists() and read(lock)['pid']==os.getpid():lock.unlink()
