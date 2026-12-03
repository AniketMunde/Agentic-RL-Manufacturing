import time
import numpy as np
import torch
from stable_baselines3 import PPO
from ...domain import ScenarioRole
from ...rl.rule_based import RuleBasedAgent
from ...utils.path_planning import PathStatus
from ..phase2.curriculum import CurriculumEnv,make_scenario
from ..phase2.evaluation import evaluate_episode,aggregate
from ..phase2d.banks import load_family,symmetry_key
from ..phase2d.protocol import passes
from ..phase2d.trainer import isolated_rng
from ..phase2e.study import actor_parameters,logits,classify,KEYS,forbidden_geometries,ACTOR_PREFIXES
from . import common as c
from .legal import Policy,legal_actions

def prepare():
    integrity=c.preserve()
    p={'version':'dagger_v1','seeds':list(c.SEEDS),'rounds':3,'collection_per_round':5000,'mixing_expert_probability':[.5,.25,0.],
        'epochs_per_round':10,'batch_size':128,'learning_rate':.0003,'adam_epsilon':1e-5,
        'selection':'Round3 epoch10, fixed before collection; no development checkpoint selection',
        'evaluation':'Full100 ID +100cross on final DAgger, masked and unmasked, each seed; first20 original fit missions/seed unmasked. Constrained BC full banks only if remaining evaluation allowance>=36000, otherwise first20 of each family/seed.',
        'collection':'Original training generator; exclude full/D4 stored banks and original BC holdout; preserve failed-state progression. Unreachable expert state is a blocker, never a fabricated label.',
        'architecture':'Unmodified original545-scalar 78598-parameter MLP; start exact Phase2E BC seed-matched checkpoint',
        'training':'Aggregate original fit9019 + all own prior round corrections; actor only, ten full epochs/round. No action masks or PPO during training.',
        'acceptance':{'success':.9,'mean_collisions':.5,'collision_per_action':.02,'timeout':.1,'fallback':0,'both_families_all_seeds':True},
        'historical_integrity':integrity,'original_data_sha256':c.read(c.ROOT/'reports/rehabilitation_phase2e/dataset.json')['sha256']}
    c.freeze('a',p,['experiments/run_phase2f.py','src/rl/phase2f/common.py','src/rl/phase2f/legal.py','src/rl/phase2f/dagger.py',
        'src/env/manufacturing_env.py','src/rl/phase2/curriculum.py','src/rl/rule_based.py','src/execution.py'])
    c.emit(phase='A_frozen',collection_cap=45000,evaluation_cap=90000)

def expert_action(agent,obs):
    action=int(agent.act(obs))
    if agent.last_path_result.status not in (PathStatus.ROUTE,PathStatus.AT_GOAL) or not legal_actions(obs)[action]:
        raise RuntimeError('Unreachable or invalid expert state: no correction label fabricated')
    return action

def collect_round(model,seed,round_number,p,blocked):
    name=f'a_collect_{seed}_{round_number}';path=c.RAW/f'dagger_{seed}_round{round_number}.npz'
    if c.completed(name):
        with np.load(path,allow_pickle=False) as archive:return {k:archive[k] for k in archive.files}
    ticket=c.Ticket(name,'a_collection',p['collection_per_round']);rng=np.random.default_rng(seed*100+round_number)
    arrays={k:[] for k in KEYS};extra={k:[] for k in ('label','executed_action','scenario_index','step','task_stage','external_reward','terminated','truncated')}
    policy=Policy(model);expert=RuleBasedAgent();episodes=[];steps=0
    while steps<p['collection_per_round']:
        index=int(rng.integers(100000));scene=make_scenario(3,'training',index)
        if symmetry_key(scene) in blocked:continue
        assert scene.role==ScenarioRole.TRAINING
        env=CurriculumEnv(3,fixed_scenario=scene);obs,_=env.reset();episode_steps=0
        try:
            while steps<p['collection_per_round']:
                correction=expert_action(expert,obs);executed=correction if rng.random()<p['mixing_expert_probability'][round_number-1] else int(policy.act(obs))
                for k in KEYS:arrays[k].append(obs[k])
                before_step=env.step_count;carrying=int(obs['context'][0]>.5)
                nxt,reward,terminated,truncated,info=env.step(executed)
                assert env.step_count==before_step+1
                for k,value in dict(label=correction,executed_action=executed,scenario_index=index,step=before_step,task_stage=carrying,external_reward=reward,terminated=terminated,truncated=truncated).items():extra[k].append(value)
                obs=nxt;steps+=1;episode_steps+=1
                if terminated or truncated:break
            episodes.append({'scenario_index':index,'steps':episode_steps,'success':bool(terminated),'partial_at_round_boundary':not(terminated or truncated)})
        finally:env.close()
    packed={k:np.asarray(v,np.float32) for k,v in arrays.items()};packed.update({k:np.asarray(v,np.float32 if k=='external_reward' else np.int32) for k,v in extra.items()})
    np.savez_compressed(path,**packed);c.exclusive(path.with_suffix('.episodes.json'),episodes);ticket.finish(steps,path,expert_probability=p['mixing_expert_probability'][round_number-1])
    return packed

def train():
    p=c.protocol('a');old=c.read(c.ROOT/'reports/rehabilitation_phase2e/state.json');meta=c.read(c.ROOT/'reports/rehabilitation_phase2e/dataset.json')
    assert c.sha256(c.ROOT/meta['file'])==p['original_data_sha256']
    with np.load(c.ROOT/meta['file'],allow_pickle=False) as file:data={k:file[k] for k in file.files}
    fit=np.flatnonzero(data['split']==0);hold=torch.tensor(np.flatnonzero(data['split']==1));original={k:torch.from_numpy(data['obs_'+k]) for k in KEYS}
    blocked=forbidden_geometries()|{row['symmetry_key'] for row in meta['episodes'] if row['split']==1}
    summaries=[]
    for seed in c.SEEDS:
        selected=next(r for r in old['runs'] if r['seed']==seed)['models']['behavior_cloning'];assert c.sha256(c.ROOT/selected['checkpoint'])==selected['sha256']
        model=PPO.load(c.ROOT/selected['checkpoint'],device='cpu');aggregated={k:[data['obs_'+k][fit]] for k in KEYS};labels=[data['action'][fit]]
        critic={k:v.clone() for k,v in model.policy.state_dict().items() if not k.startswith(ACTOR_PREFIXES)}
        for round_number in range(1,4):
            batch=collect_round(model,seed,round_number,p,blocked)
            for k in KEYS:aggregated[k].append(batch[k])
            labels.append(batch['label']);name=f'a_supervised_{seed}_{round_number}';path=c.RAW/f'dagger_{seed}_round{round_number}.zip'
            if c.completed(name):model=PPO.load(path,device='cpu');continue
            ticket=c.Ticket(name,'a_collection',0);torch.manual_seed(seed+round_number*1000)
            obs={k:torch.from_numpy(np.concatenate(v)) for k,v in aggregated.items()};target=torch.from_numpy(np.concatenate(labels)).long()
            optimizer=torch.optim.Adam(actor_parameters(model.policy),lr=p['learning_rate'],eps=p['adam_epsilon']);updates=0;history=[]
            for epoch in range(10):
                for indices in torch.randperm(len(target)).split(128):
                    optimizer.zero_grad();loss=torch.nn.functional.cross_entropy(logits(model.policy,{k:v[indices] for k,v in obs.items()}),target[indices]);loss.backward()
                    if not torch.isfinite(loss) or not all(torch.isfinite(v.grad).all() for v in actor_parameters(model.policy) if v.grad is not None):raise FloatingPointError('Nonfinite imitation update')
                    optimizer.step();updates+=1
                history.append({'epoch':epoch+1,'holdout':classify(model.policy,original,torch.from_numpy(data['action']).long(),hold)})
            assert all(torch.equal(model.policy.state_dict()[k],v) for k,v in critic.items())
            model.save(path);manifest={'sha256':c.sha256(path),'seed':seed,'round':round_number,'examples':len(target),'optimizer_updates':updates,
                'protocol_sha256':c.sha256(c.OUT/'protocol_a.json'),'parent_bc_sha256':selected['sha256'],'mask_during_training':False,'ppo_interactions':0,'critic':'Untrained BC critic unchanged; actor-only supervised updates'}
            c.exclusive(path.with_suffix('.manifest.json'),manifest);c.exclusive(path.with_suffix('.curve.json'),history);ticket.finish(0,path,optimizer_updates=updates)
            c.emit(phase='dagger',seed=seed,round=round_number,examples=len(target),holdout_accuracy=history[-1]['holdout']['action_accuracy'])
        summaries.append({'seed':seed,'checkpoint':path.relative_to(c.ROOT).as_posix(),'sha256':c.sha256(path),'parent_bc':selected})
    c.exclusive(c.OUT/'dagger_checkpoints.json',summaries)

def evaluate_task(name,scenes,model,masked,kind):
    path=c.RAW/(name+'.json')
    if c.completed(name):return c.read(path)
    ticket=c.Ticket(name,'a_evaluation',60*len(scenes));rows=[]
    with isolated_rng():
        for scene in scenes:
            row,_=evaluate_episode(3,scene,Policy(model,masked),name=kind);rows.append(row)
    result={'aggregate':aggregate(rows),'episodes':rows,'constrained_inference':masked,'checkpoint_role':kind}
    c.exclusive(path,result);ticket.finish(sum(r['steps'] for r in rows),path);return result

def evaluate_all():
    c.protocol('a');selected=c.read(c.OUT/'dagger_checkpoints.json');rows=[];details={}
    for entry in selected:
        seed=entry['seed'];model=PPO.load(c.ROOT/entry['checkpoint'],device='cpu')
        for masked,kind in ((False,'dagger'),(True,'constrained_dagger')):
            for family in ('id','cross'):
                value=evaluate_task(f'a_eval_{kind}_{seed}_{family}',load_family(family),model,masked,kind)
                rows.append({'method':kind,'seed':seed,'family':family,**value['aggregate']})
        meta=c.read(c.ROOT/'reports/rehabilitation_phase2e/dataset.json');scenes=[make_scenario(3,'training',e['index']) for e in meta['episodes'] if e['split']==0][:20]
        details[str(seed)]=evaluate_task(f'a_acquisition_{seed}',scenes,model,False,'dagger')['aggregate']
    full_bc=c.available('a_evaluation')>=36000;count=100 if full_bc else 20
    for entry in selected:
        seed=entry['seed'];model=PPO.load(c.ROOT/entry['parent_bc']['checkpoint'],device='cpu')
        for family in ('id','cross'):
            scenes=load_family(family)[:count]
            value=evaluate_task(f'a_eval_constrained_bc_{seed}_{family}',scenes,model,True,'constrained_bc')
            rows.append({'method':'constrained_bc','seed':seed,'family':family,**value['aggregate']})
            original=c.read(c.ROOT/f'runs/phase2e/seed{seed}/bc_development.json')[family]
            subset=aggregate(original['episodes'][:count]);rows.append({'method':'bc_paired_mask_subset','seed':seed,'family':family,**subset})
            rows.append({'method':'historical_bc','seed':seed,'family':family,**original['aggregate']})
    gates={}
    for method in ('dagger','constrained_dagger','constrained_bc'):
        group=[r for r in rows if r['method']==method]
        gates[method]=len(group)==6 and all(r['episodes']==100 for r in group) and all(passes({'only':{'aggregate':r}}) for r in group)
    baselines={family:c.read(c.ROOT/'reports/rehabilitation_phase2d/evidence/new_ID_baselines.json')['rows'] if family=='id' else c.read(c.ROOT/'reports/rehabilitation_phase2/evidence/baselines.json')['rows'] for family in ('id','cross')}
    astar={f:next(r for r in values if r['controller']=='astar' and (f=='id' or r.get('stage')==3 and r.get('role')=='validation'))['success_rate'] for f,values in baselines.items()}
    result={'per_seed':rows,'gates':gates,'constrained_bc_cases_per_family_seed':count,'training_acquisition':details,'astar_reused':astar,
        'masking':'Observation-derived constraint, no expert fallback, no masks during DAgger training',
        'next_action':'Close Stage3 neural navigation; proceed only to separately budgeted world model' if not any(gates.values()) else 'Preserve accepted DAgger configuration; no Stage4/5 learning authorized'}
    c.exclusive(c.OUT/'part_a_metrics.json',result);c.emit(phase='A_complete',gates=gates,bc_masked_cases=count,evaluation_remaining=c.available('a_evaluation'))
