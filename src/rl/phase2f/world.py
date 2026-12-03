"""One fixed, small transition architecture; all simulator calls are budgeted."""
import copy,json,time
import numpy as np
import torch
from torch import nn
from ...domain import Scenario,Task,DynamicEvent,ScenarioRole
from ...env import ManufacturingEnv
from ...rl.rule_based import RuleBasedAgent
from ...scenarios import scenario_fingerprint
from ..phase2.evaluation import TrivialController
from ..phase2d.banks import symmetry_key
from ..phase2.pilot import memory_bytes
from . import common as c
from .legal import DELTAS
from .model import WorldModel,SCHEMA,EVENTS,encode,decode,baseline,metrics,conditioning,predict

def prepare():
    c.preserve()
    p={'version':'world_model_v1','seeds':list(c.SEEDS),'schema':SCHEMA,'dataset_rows':{'train':20000,'development':4000,'evaluation':4000,'partial_evaluation':2000},
        'dataset_seed':730021,'collection':'New scenario namespace9,200,000+, 6x6 one task, horizon8/16/24/40, empty/horizontal/vertical static masks; exogenous known schedules in full mode. A*/random/greedy/wait/event-focused paths; all five action branches per observed state.',
        'split':'Complete scenario/D4 configuration groups disjoint before training; all counterfactual branches stay in one role; no protected-bank rollouts.',
        'architecture':{'conv_channels':[16,16],'kernel':3,'padding':1,'context_hidden':32,'fusion':[128,64],'heads':49,'parameters':sum(v.numel() for v in WorldModel().parameters())},
        'training':{'max_epochs':30,'batch_size':256,'learning_rate':.0003,'adam_epsilon':1e-8,'patience':5,'minimum_improvement':.0001,
            'loss_weights':{'motion_ce':1.,'event_bce':1.,'occupancy_bce':.5,'scaled_reward_mse':.5},
            'class_imbalance':'Training-only sqrt(negative/positive) BCE positive weights clipped1..10; motion inverse-sqrt frequency normalized/clipped0.5..3',
            'checkpoint_selection':'Lowest improving development loss; earliest tie; at most30epochs, matched per-model maximum budget and early-stop rule'},
        'baselines':['state persistence + constant -.1 time reward','public kinematic/event/known-schedule rules','canonical snapshot transition oracle','identical neural network with all action inputs zero'],
        'acceptance':{'position_accuracy':.95,'collision_f1':.9,'pickup_precision':.8,'pickup_recall':.8,'delivery_precision':.8,'delivery_recall':.8,
            'dynamic_occupancy_iou':.85,'reward_mae_max':.25,'terminated_f1':.8,'timeout_f1':.95,'all_five_motion_accuracy':.9,'position_gain_over_agnostic':.1,
            'all_three_seeds_full_information':True},
        'evaluation':'Fixed saved one-step evaluation and separate partial-observation condition. No additional simulator rollout; all reference transitions charged to collection. No validated autoregressive reconstruction, so horizons3/5/10 NOT EXECUTED.',
        'no_training_extension':True,'device':'cpu','torch_threads':1,'wall_cap_per_model_seconds':1800,'peak_process_cap_bytes':2147483648}
    assert p['architecture']['parameters']<500000
    c.freeze('b',p,['experiments/run_phase2f.py','src/rl/phase2f/common.py','src/rl/phase2f/model.py','src/rl/phase2f/legal.py','src/rl/phase2f/world.py',
        'src/env/manufacturing_env.py','src/domain.py','src/utils/path_planning.py'])
    c.emit(phase='B_frozen',parameters=p['architecture']['parameters'],initial_collection=30000)

def make_scene(index,role):
    seed=9200000+index;rng=np.random.default_rng(seed);horizon=(8,16,24,40)[index%4]
    row=int(rng.integers(1,3));gap=int(rng.integers(6))
    walls=() if index%6==0 else tuple((row,k) if index%2==0 else (k,row) for k in range(6) if k!=gap)
    free=[(r,k) for r in range(6) for k in range(6) if (r,k) not in walls]
    robot,pickup,dropoff=[free[int(i)] for i in rng.choice(len(free),3,replace=False)]
    if index%5==4:
        triples=[]
        for first in free:
            for dr,dc in DELTAS[:4]:
                second=(first[0]+dr,first[1]+dc)
                if second not in free:continue
                for er,ec in DELTAS[:4]:
                    third=(second[0]+er,second[1]+ec)
                    if third in free and third!=first:triples.append((first,second,third))
        robot,pickup,dropoff=triples[int(rng.integers(len(triples)))]
    events=[]
    for step in (1,3,7,10):
        if step<=horizon:
            cell=robot if step==1 and index%3==0 else free[int(rng.integers(len(free)))]
            events.append(DynamicEvent(step,cell,int(rng.integers(2,5))))
    return Scenario(f'phase2f-world-{role}-{seed}',(6,6),robot,walls,(Task('task0','item0',pickup,dropoff,3),),horizon,seed,tuple(events),
        'partial' if role=='partial_evaluation' else 'full',ScenarioRole.TRAINING if role=='train' else ScenarioRole.VALIDATION,operating_mode='benchmark')

def branches(env,scene):
    if scene.role==ScenarioRole.FINAL_TEST:raise PermissionError('Protected final branching forbidden')
    state=env.snapshot();rng=copy.deepcopy(env.np_random.bit_generator.state);obs=env._compute_observation();values=[]
    for action in range(5):
        env.restore_state(scene,state)
        for key in obs:assert np.array_equal(obs[key],env._compute_observation()[key])
        nxt,reward,terminated,truncated,info=env.step(action)
        assert env.np_random.bit_generator.state==rng
        values.append({'observation':obs,'action':action,'next_observation':nxt,'reward':reward,'terminated':terminated,'truncated':truncated,'info':info,'state':env.snapshot()})
    env.restore_state(scene,state);assert env.snapshot()==state and env.np_random.bit_generator.state==rng
    return values

def collect():
    p=c.protocol('b');rng=np.random.default_rng(p['dataset_seed']);seen=set();index=0;manifest={}
    for role,maximum in p['dataset_rows'].items():
        name='b_data_'+role;path=c.RAW/f'world_{role}.npz'
        if c.completed(name):
            # Whole collection phase is immutable; do not silently regenerate later roles with a different RNG stream.
            raise PermissionError('Reuse existing dataset; collection is a single non-repeatable phase')
        ticket=c.Ticket(name,'b_collection',maximum);arrays={k:[] for k in ('grid','context','action','next_grid','next_context','motion','events','occupancy','reward','group_id','scenario_index')};scenes=[];group=0
        while len(arrays['action'])<maximum:
            scene=make_scene(index,role);index+=1;key=symmetry_key(scene)
            if key in seen:continue
            seen.add(key);env=ManufacturingEnv(scenario=scene);obs,_=env.reset();style=(index-1)%5
            agent=RuleBasedAgent() if style in (0,4) else TrivialController('random' if style==1 else 'greedy' if style==2 else 'always_stay',scene.seed)
            try:
                while len(arrays['action'])<maximum:
                    chosen=int(agent.act(obs));alternatives=branches(env,scene)
                    for value in alternatives:
                        current,context=encode(value['observation']);nxt,nxt_context=encode(value['next_observation'])
                        before=np.argwhere(current[:,:,3]>.5)[0];after=np.argwhere(nxt[:,:,3]>.5)[0];motion=DELTAS.index(tuple(map(int,after-before)))
                        info=value['info'];events=[info['collision'],bool(info['reward_components']['pickup']),bool(info['reward_components']['delivery']),nxt_context[0]>.5,nxt_context[1]>.5,value['terminated'],value['truncated']]
                        record=dict(grid=current,context=context,action=value['action'],next_grid=nxt,next_context=nxt_context,motion=motion,events=events,
                            occupancy=nxt[:,:,1].reshape(-1),reward=value['reward'],group_id=group,scenario_index=index-1)
                        for k,v in record.items():arrays[k].append(v)
                    group+=1;actual=alternatives[chosen];env.restore_state(scene,actual['state']);obs=actual['next_observation']
                    if actual['terminated'] or actual['truncated']:break
                scenes.append({'index':index-1,'scenario':scene.to_dict(),'scenario_sha256':scenario_fingerprint(scene),'symmetry_key':key,'behavior':agent.name})
            finally:env.close()
        packed={k:np.asarray(v,np.int64 if k in ('action','motion','group_id','scenario_index') else np.float32) for k,v in arrays.items()}
        assert len(packed['action'])==maximum
        np.savez_compressed(path,**packed);c.exclusive(path.with_suffix('.scenarios.json'),scenes);ticket.finish(maximum,path,scenario_groups=len(scenes),snapshot_rng_verified=True)
        manifest[role]={'file':path.relative_to(c.ROOT).as_posix(),'sha256':c.sha256(path),'rows':maximum,'scenarios':len(scenes),'counterfactual_groups':group,
            'class_prevalence':{name:float(packed['events'][:,i].mean()) for i,name in enumerate(EVENTS)},'dynamic_cell_prevalence':float(packed['occupancy'].mean()),'bytes':path.stat().st_size}
        c.emit(phase='world_data',role=role,rows=maximum,scenario_groups=len(scenes))
    c.exclusive(c.OUT/'world_dataset.json',{'schema':SCHEMA,'roles':manifest,'all_five_action_branches':True,'scenario_D4_role_overlap':0,
        'snapshot_restore':'All pre/post observed fields, scenario fingerprint/task state/event clock preserved; canonical env RNG unchanged; behavior action chosen once before branching.',
        'actual_simulator_collection_transitions':sum(v['rows'] for v in manifest.values()),'protected_bank_rollouts':0})

def load_data(role):
    row=c.read(c.OUT/'world_dataset.json')['roles'][role];path=c.ROOT/row['file'];assert c.sha256(path)==row['sha256']
    with np.load(path,allow_pickle=False) as archive:return {k:archive[k] for k in archive.files}

def tensors(data):return {k:torch.from_numpy(data[k]) for k in ('grid','context','action','motion','events','occupancy','reward')}

def class_weights(train):
    n=len(train['action']);counts=torch.bincount(train['motion'],minlength=5).float();motion=counts.clamp_min(1).rsqrt();motion=(motion/motion.mean()).clamp(.5,3)
    def positive(y):
        count=y.sum(0);return torch.sqrt((n-count)/count.clamp_min(1)).clamp(1,10)
    return motion,positive(train['events']),positive(train['occupancy'])

def loss_value(output,target,weights):
    motion,events,occupancy=weights
    return (nn.functional.cross_entropy(output[:,:5],target['motion'].long(),weight=motion)+
        nn.functional.binary_cross_entropy_with_logits(output[:,5:12],target['events'],pos_weight=events)+
        .5*nn.functional.binary_cross_entropy_with_logits(output[:,12:48],target['occupancy'],pos_weight=occupancy)+
        .5*nn.functional.mse_loss(output[:,48],target['reward']/10))

def validation_loss(model,data,weights):
    total=0
    with torch.no_grad():
        for indices in torch.arange(len(data['action'])).split(256):
            batch={k:v[indices] for k,v in data.items()};total+=float(loss_value(model(batch['grid'],batch['context'],batch['action']),batch,weights))*len(indices)
    return total/len(data['action'])

def train():
    p=c.protocol('b');train=tensors(load_data('train'));dev=tensors(load_data('development'));weights=class_weights(train);results=[]
    assert all(v>0 for v in train['events'].sum(0))
    for seed in c.SEEDS:
        for aware,kind in ((True,'action_conditioned'),(False,'action_agnostic')):
            task=f'b_train_{kind}_{seed}';path=c.RAW/(task+'.pt')
            if c.completed(task):results.append(c.read(path.with_suffix('.manifest.json')));continue
            ticket=c.Ticket(task,'b_collection',0);torch.manual_seed(seed);model=WorldModel(aware);optimizer=torch.optim.Adam(model.parameters(),lr=.0003)
            generator=torch.Generator().manual_seed(seed);best=float('inf');wait=updates=0;curve=[];started=time.perf_counter();cpu=time.process_time()
            for epoch in range(1,31):
                if time.perf_counter()-started>p['wall_cap_per_model_seconds'] or memory_bytes()>p['peak_process_cap_bytes']:raise RuntimeError('World-model resource limit')
                model.train()
                for indices in torch.randperm(len(train['action']),generator=generator).split(256):
                    batch={k:v[indices] for k,v in train.items()};optimizer.zero_grad();loss=loss_value(model(batch['grid'],batch['context'],batch['action']),batch,weights)
                    loss.backward()
                    if not torch.isfinite(loss) or not all(torch.isfinite(v.grad).all() for v in model.parameters()):raise FloatingPointError('Nonfinite world-model training')
                    optimizer.step();updates+=1
                model.eval();score=validation_loss(model,dev,weights);curve.append({'epoch':epoch,'development_loss':score,'optimizer_updates':updates})
                if score<best-.0001:best=score;best_epoch=epoch;wait=0;torch.save({'state_dict':model.state_dict(),'action_conditioned':aware,'schema':SCHEMA['version']},path)
                else:wait+=1
                if epoch%10==0:c.emit(phase='world_train',seed=seed,kind=kind,epoch=epoch,development_loss=round(score,4))
                if wait>=5:break
            manifest={'seed':seed,'kind':kind,'checkpoint':path.relative_to(c.ROOT).as_posix(),'sha256':c.sha256(path),'schema':SCHEMA,'selected_epoch':best_epoch,
                'epochs_executed':len(curve),'optimizer_updates':updates,'parameters':sum(v.numel() for v in model.parameters()),'wall_seconds':time.perf_counter()-started,'cpu_seconds':time.process_time()-cpu,
                'peak_process_bytes':memory_bytes(),'protocol_sha256':c.sha256(c.OUT/'protocol_b.json'),'data_sha256':c.read(c.OUT/'world_dataset.json')['roles']['train']['sha256'],
                'class_weights':[v.tolist() for v in weights],'additional_simulator_transitions':0}
            c.exclusive(path.with_suffix('.manifest.json'),manifest);c.exclusive(path.with_suffix('.curve.json'),curve);ticket.finish(0,path,optimizer_updates=updates);results.append(manifest)
            c.emit(phase='world_model_complete',kind=kind,seed=seed,selected_epoch=best_epoch)
    c.exclusive(c.OUT/'world_checkpoints.json',results)

def load_model(entry):
    path=c.ROOT/entry['checkpoint'];assert c.sha256(path)==entry['sha256']
    saved=torch.load(path,map_location='cpu',weights_only=True);assert saved['schema']==SCHEMA['version']
    model=WorldModel(saved['action_conditioned']);model.load_state_dict(saved['state_dict']);model.eval();return model

def predictions(model,data):
    outputs=[]
    with torch.no_grad():
        for start in range(0,len(data['action']),256):
            end=start+256;outputs.append(model(torch.from_numpy(data['grid'][start:end]),torch.from_numpy(data['context'][start:end]),torch.from_numpy(data['action'][start:end])))
    return decode(torch.cat(outputs))

def evaluate_all():
    p=c.protocol('b');entries=c.read(c.OUT/'world_checkpoints.json');rows=[];baselines={}
    for role in ('evaluation','partial_evaluation'):
        data=load_data(role);base={}
        for name,kinematic in [('persistence',False),('public_rules',True)]:base[name]=metrics(baseline(data,kinematic),data)
        oracle={'motion':data['motion'],'events':data['events'].astype(bool),'occupancy':data['occupancy'].astype(bool),'reward':data['reward']}
        base['canonical_simulator_oracle']=metrics(oracle,data);baselines[role]=base
        for entry in entries:
            model=load_model(entry);pred=predictions(model,data);score=metrics(pred,data);contrast=conditioning(pred,data)
            samples=[]
            for i in range(10):predict(model,data['grid'][i],data['context'][i],int(data['action'][i]))
            for i in range(100):
                started=time.perf_counter();predict(model,data['grid'][i],data['context'][i],int(data['action'][i]));samples.append((time.perf_counter()-started)*1000)
            rows.append({'kind':entry['kind'],'seed':entry['seed'],'condition':role,'metrics':score,'action_conditioning':contrast,
                'mean_inference_ms':float(np.mean(samples)),'p95_inference_ms':float(np.quantile(samples,.95)),
                'latency_scope':'100 CPU1-thread batch1 input tensor conversion + neural inference/decoding, after10 warmups; no simulator step'})
    gates={}
    for row in rows:
        if row['condition']!='evaluation' or row['kind']!='action_conditioned':continue
        m=row['metrics'];e=m['events'];agnostic=next(r for r in rows if r['condition']=='evaluation' and r['kind']=='action_agnostic' and r['seed']==row['seed'])
        checks={'position':m['position_accuracy']>=.95,'collision':e['collision']['f1']>=.9,
            'pickup':e['pickup']['precision']>=.8 and e['pickup']['recall']>=.8,'delivery':e['delivery']['precision']>=.8 and e['delivery']['recall']>=.8,
            'occupancy':m['dynamic_occupancy_iou']>=.85,'reward':m['reward_mae']<=.25,'termination':e['terminated']['f1']>=.8,'timeout':e['timeout']['f1']>=.95,
            'counterfactual_motion':row['action_conditioning']['all_five_motion_predictions_correct']>=.9,
            'action_advantage':m['position_accuracy']-agnostic['metrics']['position_accuracy']>=.1}
        gates[str(row['seed'])]={'checks':checks,'passed':all(checks.values())}
    result={'per_seed':rows,'baselines':baselines,'gates':gates,'accepted':all(v['passed'] for v in gates.values()) and len(gates)==3,
        'additional_simulator_evaluation_transitions':0,'unique_saved_reference_transitions':6000,
        'multistep':{'horizon1':'EVALUATED','horizons3_5_10':'NOT EXECUTED','reason':SCHEMA['multistep']},
        'scope':'Full-information next-birth inputs are known schedules, not learned anticipation. Partial evaluation with absent future/lifetimes is a separate condition. Public rules/oracle are deterministic upper references, not learned competitors.'}
    c.exclusive(c.OUT/'part_b_metrics.json',result);c.emit(phase='B_complete',accepted=result['accepted'],position_accuracy={f"{r['kind']}_{r['seed']}":round(r['metrics']['position_accuracy'],4) for r in rows if r['condition']=='evaluation'})
