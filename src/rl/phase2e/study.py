"""Frozen BC -> original-reward PPO; explicit budgets and immutable completed runs."""
import csv
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Logger

from ...domain import ScenarioRole
from ...rl.rule_based import RuleBasedAgent
from ...scenarios import scenario_fingerprint,load_scenario
from ..combined.control import atomic,exclusive,read
from ..combined.research import DiagnosticPPO
from ..phase2.curriculum import CurriculumEnv,make_scenario
from ..phase2.evaluation import evaluate_episode,aggregate,optimal_static_steps
from ..phase2.pilot import build_model,make_vector,JsonLogger,memory_bytes
from ..phase2.protocol import ROOT,sha256,source_hash
from ..phase2d.banks import load_family,symmetry_key
from ..phase2d.protocol import preservation,passes,selection_key
from ..phase2d.trainer import isolated_rng

OUT=ROOT/'reports/rehabilitation_phase2e'
RAW=ROOT/'runs/phase2e'
OLD=ROOT/'reports/rehabilitation_phase2d'
KEYS=('context','grid','schedule','tasks')
ACTOR_PREFIXES=('features_extractor.','pi_features_extractor.','mlp_extractor.policy_net.','action_net.')
SEEDS=(101,202,303)
PPO_CAP=24576


def emit(**values):print(json.dumps(values,allow_nan=False),flush=True)


def preserve():
    count=preservation()
    index=read(OLD/'evidence/artifact_index.json')['files']
    for row in index:
        if sha256(ROOT/row['path'])!=row['sha256']:raise PermissionError('Historical raw artifact changed: '+row['path'])
    # All committed historical paths, not just selected checkpoints, remain byte-identical.
    if subprocess.check_output(['git','diff','--diff-filter=MDRT','0aa4933','--','src','experiments','scenarios','reports/rehabilitation_phase2d',
        '.gitignore','README.md','THIRD_PARTY_NOTICES.md','requirements.txt'],cwd=ROOT).strip():
        raise PermissionError('Historical source/evidence changed')
    return {'protected_manifest_files':count,'phase2d_raw_artifacts':len(index),'baseline_commit':'0aa493331afe08ffeca87cf760cc7b302adac222'}


def sources():
    paths=['experiments/run_phase2e.py',*[(p.relative_to(ROOT).as_posix()) for p in (ROOT/'src/rl/phase2e').glob('*.py')],
        'src/env/manufacturing_env.py','src/execution.py','src/rl/rule_based.py','src/rl/phase2/curriculum.py',
        'src/rl/phase2/evaluation.py','src/rl/phase2/pilot.py','src/rl/phase2d/banks.py','src/rl/phase2d/protocol.py']
    return {p:source_hash(ROOT/p) for p in sorted(paths)}


def protocol():
    anchor=read(OUT/'protocol_digest.json');path=OUT/anchor.get('file','protocol.json')
    if sha256(path)!=anchor['sha256']:raise PermissionError('Frozen protocol changed')
    p=read(path)
    if p['seeds']!=list(SEEDS) or p['ppo_interactions_per_seed']!=PPO_CAP or p['ppo_interactions_total']!=PPO_CAP*3 or p['ppo_checkpoints']!=[0,8192,16384,PPO_CAP]:
        raise PermissionError('Unauthorized seed/budget/checkpoint configuration')
    if p['source_hashes']!=sources():raise PermissionError('Frozen source changed; reconcile before learning')
    if sha256(ROOT/'scenarios/phase2d_v1/manifest.json')!=p['development_bank_sha256']:raise PermissionError('Bank changed')
    return p,anchor['sha256']


def prepare():
    OUT.mkdir(parents=True,exist_ok=True);RAW.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():raise FileExistsError('Protocol already frozen')
    integrity=preserve()
    p={'version':'phase2e_v1','parent_commit':'0aa4933','seeds':list(SEEDS),
        'architecture':'Original Stage3 MultiInputPolicy, 545 flattened public scalars, pi/vf [64,64] Tanh; 78598 parameters',
        'ppo':read(OLD/'PHASE2D_FROZEN_PROTOCOL.json')['ppo'],
        'data':{'seed':2042,'train_example_target':9000,'holdout_example_target':1000,
            'maximum_examples':25000,'complete_episodes':True,'initial_target':10000,
            'distribution':'Unmodified phase2_curriculum_v1 stage3 training generator, indices 0..99999',
            'split':'Fixed random permutation; full scenarios/D4 equivalence disjoint across fit and holdout and all frozen stored banks',
            'coverage_required':'All 12 horizontal wall masks, all four movement actions, pickup and delivery phases',
            'expert':'Unmodified public-observation RuleBasedAgent; actual CurriculumEnv.step transitions; no augmentation/DAgger'},
        'supervised':{'max_epochs':30,'batch_size':128,'learning_rate':.0003,'optimizer':'Adam eps1e-5',
            'patience':5,'minimum_loss_improvement':.0001,'selection':'scenario-disjoint training-holdout cross entropy improving selected loss by >=1e-4; earliest tie',
            'loss':'categorical cross entropy on expert action; actor parameters only; no value targets'},
        'ppo_interactions_per_seed':PPO_CAP,'ppo_interactions_total':PPO_CAP*3,
        'ppo_checkpoints':[0,8192,16384,PPO_CAP],
        'ppo_selection':'Phase2D lexicographic min family success, mean success, completion, fewer collisions/steps, earliest; positive-interaction checkpoints only',
        'transfer':'Explicit feature extractor and actor-only tensor names; exact logits equality; fresh original-seed critic and fresh PPO optimizer',
        'reward':'Original external reward_v1 only; finite timeout absorbing, no bootstrap, original TrainingAdapter',
        'gate':{'success_per_seed_each_family':.90,'mean_collisions':.5,'collision_rate_per_action':.02,'timeout_rate':.10,'fallback':False},
        'families':['id','cross'],'training_probe':'First 100 fit and first 100 holdout scenarios, same for all policies; post-selection diagnostic only',
        'evaluation':'Deterministic canonical runner primary; seeded stochastic diagnostic at selected checkpoints; no final/shift rollout',
        'development_bank_sha256':sha256(ROOT/'scenarios/phase2d_v1/manifest.json'),
        'source_hashes':sources(),'runtime':{'device':'cpu','torch_threads':1,'interop_threads':1,'python':'3.10',
            'dependency_lock_sha256':sha256(ROOT/'requirements.lock.txt'),
            'installed_versions':{name:importlib.metadata.version(name) for name in ('torch','stable-baselines3','numpy','gymnasium')}},
        'wall_limit_seconds':7200,'peak_memory_limit_bytes':2147483648,'extra_experiments':False,
        'continuation':'Completed outputs immutable; interrupted runs block automatic repeat; no exact environment continuation claimed'}
    exclusive(OUT/'protocol.json',p);exclusive(OUT/'protocol_digest.json',{'sha256':sha256(OUT/'protocol.json')})
    exclusive(OUT/'state.json',{'phase':'prepared','runs':[],'ppo_interactions':0,'expert_generation_transitions':0,'evaluation_transitions':0,
        'supervised_optimizer_updates':0,'protocol_sha256':sha256(OUT/'protocol.json'),'historical_integrity':integrity,'remote_writes':0})
    registry=read(OLD/'EXPERIMENT_REGISTRY.json')['runs']
    best=max(registry,key=lambda r:selection_key({f:{'aggregate':r['selected_families'][f]} for f in ('id','cross')},r['selected_at']))
    essential={'best_balanced_checkpoint':{k:best[k] for k in ('arm','training_seed','selected_checkpoint','selected_sha256','selected_at','selected_families')},
        'historical_training_sampled_success':[{'arm':r['arm'],'seed':r['training_seed'],'success':r['training_diagnostics']['training_success_rate']} for r in registry],
        'finding':'Original/C/D fail to acquire reliable training behavior, so orientation shift alone does not explain failure. B learns partially on horizontal training and development with a further vertical drop; no all-seed gate passed.',
        'contract_inspection':'Public grid/context/task inputs, action order UP/DOWN/LEFT/RIGHT/STAY, automatic pickup/delivery, reward_v1 and finite timeout wrapper match existing tested contracts; no source defect established.',
        'caveat':'Sampled cumulative training episodes and selected deterministic development scores are different estimands; direct same-policy training-family probes are collected separately.'}
    exclusive(OUT/'diagnosis.json',essential);emit(phase='prepared',historical_best=f"B seed {best['training_seed']}",sources=len(p['source_hashes']))


def forbidden_geometries():
    # Read definitions only, including protected final roles; never execute them.
    keys=set()
    for row in read(ROOT/'scenarios/phase2_v1/manifest.json')['entries']:
        if row['stage']==3:keys.add(symmetry_key(load_scenario(ROOT/'scenarios/phase2_v1'/row['path'])))
    for family in ('id','cross','debug'):
        keys.update(symmetry_key(s) for s in load_family(family))
    return keys


def expert_episode(scenario):
    if scenario.role!=ScenarioRole.TRAINING:raise PermissionError('Expert data must be training-only')
    env=CurriculumEnv(3,fixed_scenario=scenario);agent=RuleBasedAgent();obs,_=env.reset();records=[]
    optimal=optimal_static_steps(scenario,3)
    try:
        for step in range(60):
            action=int(agent.act(obs));stage=int(obs['context'][0]>.5)
            before=np.argwhere(obs['grid'][:,:,3]>.5)[0]
            nxt,reward,terminated,truncated,info=env.step(action)
            after=np.argwhere(nxt['grid'][:,:,3]>.5)[0]
            assert tuple(after-before)==((-1,0),(1,0),(0,-1),(0,1),(0,0))[action]
            assert not info['collision'] and reward==sum(info['reward_components'].values())
            assert env.observation_space.contains(obs) and env.observation_space.contains(nxt)
            records.append((obs,action,nxt,reward,terminated,truncated,stage,step))
            obs=nxt
            if terminated or truncated:
                assert terminated and not truncated and info['tasks_completed']==1 and len(records)==optimal
                return records
        raise RuntimeError('Expert failed its reachable training mission')
    finally:env.close()


def data():
    p,digest=protocol();path=RAW/'expert.npz'
    if path.exists() or (OUT/'dataset.json').exists():raise FileExistsError('Do not repeat expert generation')
    cfg=p['data'];blocked=forbidden_geometries();used=set();arrays={k:[] for k in ['action','reward','terminated','truncated','task_stage','step','mission_stage','scenario_index','episode_id','expert_path_length','split']}
    for key in KEYS:arrays['obs_'+key]=[];arrays['next_'+key]=[]
    scenarios=[];counts=[0,0];walls=set();actions=Counter();started=time.perf_counter();cpu=time.process_time()
    order=np.random.default_rng(cfg['seed']).permutation(100000)
    for index in order:
        split=0 if counts[0]<cfg['train_example_target'] else 1
        if counts[1]>=cfg['holdout_example_target']:break
        s=make_scenario(3,'training',int(index));key=symmetry_key(s)
        if key in blocked or key in used:continue
        used.add(key);records=expert_episode(s);episode=len(scenarios);walls.add(s.static_obstacles)
        scenarios.append({'index':int(index),'scenario_id':s.scenario_id,'seed':s.seed,'split':split,'examples':len(records),
            'scenario_sha256':scenario_fingerprint(s),'symmetry_key':key,'expert_path_length':len(records)})
        for obs,action,nxt,reward,terminated,truncated,stage,step in records:
            for name in KEYS:arrays['obs_'+name].append(obs[name]);arrays['next_'+name].append(nxt[name])
            values={'action':action,'reward':reward,'terminated':terminated,'truncated':truncated,'task_stage':stage,'step':step,
                'mission_stage':3,'scenario_index':int(index),'episode_id':episode,'expert_path_length':len(records),'split':split}
            for name,value in values.items():arrays[name].append(value)
            actions[action]+=1
        counts[split]+=len(records)
        if sum(counts)>cfg['maximum_examples']:raise PermissionError('Expert example cap exceeded')
    assert counts[0]>=cfg['train_example_target'] and counts[1]>=cfg['holdout_example_target']
    assert len(walls)==12 and all(actions[a]>0 for a in range(4)) and {0,1}==set(arrays['task_stage'])
    packed={k:np.asarray(v,dtype=np.float32 if k.startswith(('obs_','next_')) or k=='reward' else np.int32) for k,v in arrays.items()}
    np.savez_compressed(path,**packed)
    # Identical public model inputs with different labels detect contradictory expert targets.
    labels={};conflicts=duplicates=0
    for i,action in enumerate(packed['action']):
        h=hashlib.sha256(b''.join(packed['obs_'+k][i].tobytes() for k in KEYS)).hexdigest()
        if h in labels:duplicates+=1;conflicts+=int(labels[h]!=int(action))
        labels[h]=int(action)
    meta={'protocol_sha256':digest,'sha256':sha256(path),'file':path.relative_to(ROOT).as_posix(),'examples':sum(counts),
        'fit_examples':counts[0],'holdout_examples':counts[1],'generation_environment_transitions':sum(counts),'episodes':scenarios,
        'horizontal_wall_masks':len(walls),'expert_action_counts':dict(actions),'exact_input_duplicate_examples':duplicates,
        'contradictory_exact_input_labels':conflicts,'wall_seconds':time.perf_counter()-started,'cpu_seconds':time.process_time()-cpu,
        'bytes':path.stat().st_size,'training_data_only':True,'validation_or_final_expert_examples':0,
        'metadata_schema':{'task_stage':'0=seek pickup, 1=carrying to dropoff','mission_stage':'curriculum stage3',
            'scenario_index':'Original training generator index; scenario ID and seed in episodes[episode_id]',
            'expert_path_length':'Total complete optimal mission action count, including pickup and delivery'}}
    exclusive(OUT/'dataset.json',meta)
    state=read(OUT/'state.json');state.update(phase='data_ready',expert_generation_transitions=sum(counts));atomic(OUT/'state.json',state)
    emit(phase='data_ready',examples=sum(counts),fit=counts[0],holdout=counts[1],episodes=len(scenarios),masks=len(walls),bytes=meta['bytes'])


def actor_parameters(policy):
    return [v for k,v in policy.named_parameters() if k.startswith(ACTOR_PREFIXES)]


def logits(policy,obs):
    features=policy.extract_features(obs)
    return policy.action_net(policy.mlp_extractor.forward_actor(features))


def transfer_actor(source,target,observations):
    src=source.state_dict();dst=target.state_dict();critic_before={k:v.clone() for k,v in dst.items() if not k.startswith(ACTOR_PREFIXES)}
    names=[k for k in src if k.startswith(ACTOR_PREFIXES)]
    assert names and all(k in dst and dst[k].shape==src[k].shape for k in names)
    for k in names:dst[k]=src[k].clone()
    target.load_state_dict(dst)
    assert all(torch.equal(target.state_dict()[k],v) for k,v in critic_before.items())
    with torch.no_grad():
        before=logits(source,observations);after=logits(target,observations)
    if not torch.equal(before,after):raise AssertionError('Actor transfer changed action logits')
    return {'tensor_names':names,'maximum_logit_difference':float((before-after).abs().max()),'critic':'fresh seeded initialization; all critic tensors verified unchanged','optimizer':'fresh PPO Adam, no supervised optimizer state'}


def classify(policy,obs,actions,indices,batch=256):
    loss=correct=0
    with torch.no_grad():
        for sub in indices.split(batch):
            scores=logits(policy,{k:v[sub] for k,v in obs.items()})
            loss+=float(torch.nn.functional.cross_entropy(scores,actions[sub],reduction='sum'))
            correct+=int((scores.argmax(1)==actions[sub]).sum())
    return {'cross_entropy':loss/len(indices),'action_accuracy':correct/len(indices)}


def checkpoint(model,path,kind,seed,digest,extra=None):
    model.save(path);h=sha256(path);env=CurriculumEnv(3)
    try:contract=env.observation_contract()
    finally:env.close()
    manifest={'sha256':h,'model_hash':h,'phase':'2e','controller':kind,'training_seed':seed,'curriculum_stage':3,
        'observation_schema_version':'manufacturing_observation_v2','observation_contract':contract,'action_schema':'grid_actions_v1',
        'protocol_sha256':digest,'source_hashes':sources(),'actual_training_timesteps':int(model.num_timesteps),
        'reward':'reward_v1 external unchanged','fallback_allowed':False,'supervised_value_function':False,
        'parent_commit':'0aa4933','parameters':sum(p.numel() for p in model.policy.parameters()),**(extra or {})}
    atomic(path.with_suffix('.manifest.json'),manifest);return h


def evaluate(model,scenarios,name,checkpoint_hash,stochastic=False):
    rows=[];trajectories=[];kept=Counter()
    with isolated_rng():
        for scenario in scenarios:
            inference_seed=7301+scenario.seed*17
            if stochastic:torch.manual_seed(inference_seed)
            row,result=evaluate_episode(3,scenario,DiagnosticPPO(model,deterministic=not stochastic),name=name,checkpoint_hash=checkpoint_hash)
            result=replace(result,controller=replace(result.controller,configuration={**result.controller.configuration,
                'deterministic':not stochastic,'inference_mode':'stochastic_diagnostic' if stochastic else 'deterministic',
                'inference_seed':inference_seed if stochastic else None}))
            row.update(deterministic=not stochastic,inference_seed=inference_seed if stochastic else None)
            rows.append(row);category='success' if row['success'] else 'failure'
            if kept[category]<1:
                trajectories.append({'category':category,'result':result.to_dict()});kept[category]+=1
    return {'aggregate':aggregate(rows),'episodes':rows,'representative_trajectories':trajectories}


def family_evaluation(model,kind,h,directory,label):
    values={f:evaluate(model,load_family(f),kind,h) for f in ('id','cross')}
    exclusive(directory/(label+'.json'),values)
    state=read(OUT/'state.json');state['evaluation_transitions']+=sum(v['aggregate']['total_execution_steps'] for v in values.values());atomic(OUT/'state.json',state)
    return values


class FineTuneDiagnostics(BaseCallback):
    def __init__(self,started):
        super().__init__();self.started=started;self.actions=np.zeros(5,dtype=np.int64);self.argmax=np.zeros(5,dtype=np.int64)
        self.entropy_sum=self.samples=0;self.episodes=[]
    def _on_step(self):
        if self.model.num_timesteps>PPO_CAP:raise PermissionError('PPO per-seed cap exceeded')
        if time.perf_counter()-self.started>7200 or memory_bytes()>2147483648:raise RuntimeError('Resource limit')
        if not np.isfinite(self.locals['rewards']).all():raise FloatingPointError('Nonfinite reward')
        with torch.no_grad():dist=self.model.policy.get_distribution(self.locals['obs_tensor'])
        self.actions+=np.bincount(self.locals['actions'].reshape(-1),minlength=5)
        self.argmax+=np.bincount(dist.distribution.probs.argmax(1).numpy(),minlength=5)
        self.entropy_sum+=float(dist.entropy().sum());self.samples+=4
        for info in self.locals['infos']:
            if 'episode' in info:self.episodes.append(info['episode'])
        return True
    def summary(self):
        return {'sampled_actions':self.actions.tolist(),'deterministic_argmax_on_training_states':self.argmax.tolist(),
            'mean_training_entropy':self.entropy_sum/max(self.samples,1),'training_episodes':len(self.episodes),
            'sampled_training_success':float(np.mean([e['success'] for e in self.episodes])) if self.episodes else None}


def train_seed(p,digest,seed,packed,meta):
    state=read(OUT/'state.json')
    existing=[r for r in state['runs'] if r['seed']==seed]
    if existing:
        if existing[0]['status']!='completed':raise PermissionError('Interrupted/reserved seed blocks automatic repeat')
        for model in existing[0]['models'].values():
            if sha256(ROOT/model['checkpoint'])!=model['sha256']:raise PermissionError('Completed checkpoint changed')
        emit(seed=seed,status='already_completed');return
    if sum(r['reserved_ppo'] for r in state['runs'])+PPO_CAP>PPO_CAP*3:raise PermissionError('Total PPO allocation exceeded')
    directory=RAW/f'seed{seed}';directory.mkdir(exist_ok=False)
    row={'seed':seed,'status':'active','reserved_ppo':PPO_CAP,'actual_ppo':0,'directory':directory.relative_to(ROOT).as_posix()}
    state['runs'].append(row);atomic(OUT/'state.json',state)
    obs={k:torch.from_numpy(packed['obs_'+k]) for k in KEYS};actions=torch.from_numpy(packed['action']).long()
    fit=torch.from_numpy(np.flatnonzero(packed['split']==0));hold=torch.from_numpy(np.flatnonzero(packed['split']==1))
    vector=make_vector(3,seed,p['ppo']);model=build_model(vector,seed,p['ppo']);assert sum(x.numel() for x in model.policy.parameters())==78598
    assert not model.policy.optimizer.state
    cfg=p['supervised'];optimizer=torch.optim.Adam(actor_parameters(model.policy),lr=cfg['learning_rate'],eps=1e-5)
    initial_critic={k:v.clone() for k,v in model.policy.state_dict().items() if not k.startswith(ACTOR_PREFIXES)}
    rng=torch.Generator().manual_seed(seed);best=float('inf');wait=updates=0;history=[];bc_path=directory/'behavior_cloning.zip'
    started=time.perf_counter();cpu=time.process_time()
    try:
        for epoch in range(1,cfg['max_epochs']+1):
            if time.perf_counter()-started>p['wall_limit_seconds'] or memory_bytes()>p['peak_memory_limit_bytes']:raise RuntimeError('Supervised resource limit')
            model.policy.set_training_mode(True)
            for indices in fit[torch.randperm(len(fit),generator=rng)].split(cfg['batch_size']):
                optimizer.zero_grad();pred=logits(model.policy,{k:v[indices] for k,v in obs.items()})
                loss=torch.nn.functional.cross_entropy(pred,actions[indices]);loss.backward()
                if not torch.isfinite(loss) or not all(torch.isfinite(v.grad).all() for v in actor_parameters(model.policy) if v.grad is not None):raise FloatingPointError('Nonfinite BC update')
                optimizer.step();updates+=1
            model.policy.set_training_mode(False)
            training=classify(model.policy,obs,actions,fit);validation=classify(model.policy,obs,actions,hold)
            history.append({'epoch':epoch,'optimizer_updates':updates,'fit':training,'holdout':validation})
            if validation['cross_entropy']<best-cfg['minimum_loss_improvement']:
                best=validation['cross_entropy'];best_epoch=epoch;model.save(bc_path);wait=0
            else:wait+=1
            atomic(directory/'supervised_curve.json',history)
            if epoch%5==0:emit(seed=seed,phase='behavior_cloning',epoch=epoch,holdout_accuracy=round(validation['action_accuracy'],4))
            if wait>=cfg['patience']:break
        assert all(torch.equal(model.policy.state_dict()[k],v) for k,v in initial_critic.items())
        bc_wall=time.perf_counter()-started;bc_cpu=time.process_time()-cpu
        model=PPO.load(bc_path,device='cpu');bc_hash=checkpoint(model,bc_path,'behavior_cloning',seed,digest,{'selected_epoch':best_epoch,'optimizer_updates_executed':updates,'dataset_sha256':meta['sha256']})
        # Verify serialization preserves observations -> logits before any mission evaluation.
        reloaded=PPO.load(bc_path,device='cpu');sample={k:v[:64] for k,v in obs.items()}
        with torch.no_grad():assert torch.equal(logits(model.policy,sample),logits(reloaded.policy,sample))
        bc_eval=family_evaluation(model,'behavior_cloning',bc_hash,directory,'bc_development')
        bc_classification={'fit':classify(model.policy,obs,actions,fit),'holdout':classify(model.policy,obs,actions,hold)}
        fine=build_model(vector,seed,p['ppo']);transfer=transfer_actor(model.policy,fine.policy,sample)
        assert not fine.policy.optimizer.state
        fine_hash=checkpoint(fine,directory/'expert_initialized_000000.zip','expert_initialized_ppo',seed,digest,{'initialization_checkpoint_sha256':bc_hash,'transfer':transfer})
        with torch.no_grad():assert torch.equal(logits(PPO.load(directory/'expert_initialized_000000.zip').policy,sample),logits(model.policy,sample))
        fine.set_logger(Logger(str(directory),[JsonLogger(directory/'ppo_optimization.jsonl')]))
        optimizer_steps=[0];original_step=fine.policy.optimizer.step
        def counted_step(*args,**kwargs):
            output=original_step(*args,**kwargs);optimizer_steps[0]+=1;return output
        fine.policy.optimizer.step=counted_step
        callback=FineTuneDiagnostics(time.perf_counter());wall=cpu_total=0.;best_fine=None;fine_metrics=[]
        for target in p['ppo_checkpoints'][1:]:
            segment=target-fine.num_timesteps;assert segment%512==0 and 0<segment<=PPO_CAP and target<=PPO_CAP
            tic=time.perf_counter();c=time.process_time()
            fine.learn(total_timesteps=segment,reset_num_timesteps=fine.num_timesteps==0,callback=callback,progress_bar=False)
            wall+=time.perf_counter()-tic;cpu_total+=time.process_time()-c
            if not all(torch.isfinite(v).all() for v in fine.policy.parameters()):raise FloatingPointError('Nonfinite PPO model')
            path=directory/f'expert_initialized_{target:06d}.zip'
            h=checkpoint(fine,path,'expert_initialized_ppo',seed,digest,{'initialization_checkpoint_sha256':bc_hash,'transfer':transfer})
            state=read(OUT/'state.json');current=next(r for r in state['runs'] if r['seed']==seed);current['actual_ppo']=int(fine.num_timesteps)
            state['ppo_interactions']=sum(r['actual_ppo'] for r in state['runs']);assert state['ppo_interactions']<=PPO_CAP*3;atomic(OUT/'state.json',state)
            evaluation=family_evaluation(fine,'expert_initialized_ppo',h,directory,f'ppo_development_{target:06d}')
            entry={'interactions':target,'optimizer_updates':optimizer_steps[0],'checkpoint':path.relative_to(ROOT).as_posix(),'sha256':h,'families':{f:v['aggregate'] for f,v in evaluation.items()}}
            fine_metrics.append(entry);key=selection_key(evaluation,target)
            if best_fine is None or key>best_fine[0]:best_fine=(key,entry)
            emit(seed=seed,phase='expert_initialized_ppo',interactions=target,success={f:v['aggregate']['success_rate'] for f,v in evaluation.items()})
        models={'behavior_cloning':{'checkpoint':bc_path.relative_to(ROOT).as_posix(),'sha256':bc_hash,'families':{f:v['aggregate'] for f,v in bc_eval.items()},
            'selected_epoch':best_epoch,'classification':bc_classification,'passed_seed_gate':passes(bc_eval)},
            'expert_initialized_ppo':{**best_fine[1],'passed_seed_gate':passes({f:{'aggregate':v} for f,v in best_fine[1]['families'].items()})}}
        result={**row,'status':'completed','models':models,'actual_ppo':int(fine.num_timesteps),'ppo_checkpoints':fine_metrics,
            'supervised_epochs_executed':len(history),'supervised_optimizer_updates':updates,'supervised_wall_seconds':bc_wall,'supervised_cpu_seconds':bc_cpu,
            'ppo_optimizer_updates':optimizer_steps[0],'ppo_learning_wall_seconds':wall,'ppo_learning_cpu_seconds':cpu_total,'peak_process_bytes':memory_bytes(),'transfer':transfer,'training_behavior':callback.summary(),
            'dataset_sha256':meta['sha256'],'protocol_sha256':digest,'held_out_final_rollouts':0,'fallback_allowed':False}
        exclusive(directory/'result.json',result)
        state=read(OUT/'state.json');state['runs']=[result if r['seed']==seed else r for r in state['runs']]
        state['supervised_optimizer_updates']=sum(r.get('supervised_optimizer_updates',0) for r in state['runs']);state['phase']='training';atomic(OUT/'state.json',state)
        emit(seed=seed,status='completed',bc_gate=models['behavior_cloning']['passed_seed_gate'],ppo_gate=models['expert_initialized_ppo']['passed_seed_gate'])
    except BaseException as error:
        state=read(OUT/'state.json');r=next(r for r in state['runs'] if r['seed']==seed)
        r.update(status='interrupted',error_type=type(error).__name__,automatic_restart=False,supervised_optimizer_updates=updates,
            actual_ppo=int(fine.num_timesteps) if 'fine' in locals() else 0)
        state['ppo_interactions']=sum(r['actual_ppo'] for r in state['runs']);atomic(OUT/'state.json',state);raise
    finally:vector.close()


def train():
    p,digest=protocol();meta=read(OUT/'dataset.json')
    if sha256(ROOT/meta['file'])!=meta['sha256']:raise PermissionError('Dataset changed')
    if any(r['status']!='completed' for r in read(OUT/'state.json')['runs']):raise PermissionError('Unresolved run; no automatic continuation')
    with np.load(ROOT/meta['file'],allow_pickle=False) as data_file:packed={k:data_file[k] for k in data_file.files}
    for seed in SEEDS:train_seed(p,digest,seed,packed,meta)


def finish():
    # Implemented below the training core; one-time saved-metric finalization only.
    from .results import finish_results
    finish_results()


def execute(action):
    if sys.version_info[:2]!=(3,10):raise RuntimeError('Use the existing supported Python 3.10 CPU runtime')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    if action=='prepare':return prepare()
    RAW.mkdir(exist_ok=True,parents=True);lock=RAW/'ACTIVE.lock'
    with lock.open('x') as stream:
        json.dump({'pid':os.getpid(),'action':action},stream);stream.flush()
    try:return {'data':data,'train':train,'finish':finish}[action]()
    finally:lock.unlink()
