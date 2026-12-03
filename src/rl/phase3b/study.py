import json,time,copy
import numpy as np
import torch
from torch import nn
from ...domain import Scenario,Task,DynamicEvent,ScenarioRole
from ...env import ManufacturingEnv
from ...rl.rule_based import RuleBasedAgent
from ...scenarios import load_scenario,scenario_fingerprint
from ..phase2.evaluation import TrivialController
from ..phase2d.banks import symmetry_key
from ..phase2e.study import forbidden_geometries
from ..phase2f.world import load_model as old_model,load_data as old_data,predictions as old_predictions
from . import common as c
from .state import PublicState,reconstruct,VERSION

def diagnose():
    c.OUT.mkdir(parents=True,exist_ok=True);rows=[];history_evidence=[]
    entries=c.read(c.ROOT/'reports/rehabilitation_phase2f/world_checkpoints.json')
    for role in ('train','development'):
        data=old_data(role);current=data['grid'][:,:,:,1].reshape(-1,36)>.5;actual=data['occupancy']>.5;born=actual&~current;removed=current&~actual
        history=[];last=None;age_counts=np.zeros(4);age_removals=np.zeros(4)
        for i in range(0,len(current),5):
            if data['scenario_index'][i]!=last:history=[];last=data['scenario_index'][i]
            history=(history+[current[i].reshape(6,6)])[-4:];h=np.zeros((1,4,6,6));h[0,-len(history):]=history;v=np.r_[np.zeros(4-len(history)),np.ones(len(history))][None]
            age=ages(h,v).reshape(36)
            for a in range(4):
                mask=current[i]&(age==a);age_counts[a]+=mask.sum();age_removals[a]+=(removed[i]&mask).sum()
        history_evidence.append({'role':role,'occupancy_targets_identical_across_all_five_candidate_actions':bool(np.all(actual.reshape(-1,5,36)==actual[::5,None])),
            'observable_age_cells':age_counts.astype(int).tolist(),'removal_frequency_by_observable_age':(age_removals/np.maximum(age_counts,1)).tolist()})
        for entry in entries:
            if entry['kind']!='action_conditioned':continue
            model=old_model(entry);outputs=[]
            with torch.no_grad():
                for start in range(0,len(current),256):outputs.append(model(torch.tensor(data['grid'][start:start+256]),torch.tensor(data['context'][start:start+256]),torch.tensor(data['action'][start:start+256])))
            raw=torch.cat(outputs);probs=torch.sigmoid(raw[:,12:48]).numpy();pred=probs>=.5;events=raw[:,5:12].numpy()>=0;reward=raw[:,48].numpy()*10;motion=raw[:,:5].argmax(1).numpy()
            union=(pred|actual).sum(1);nonempty=actual.any(1);foreground=probs[actual]
            rows.append({'role':role,'seed':entry['seed'],'foreground_prevalence':float(actual.mean()),'nonempty_frames':int(nonempty.sum()),
                'probability_quantiles_foreground':np.quantile(foreground,[0,.25,.5,.75,1]).tolist(),'probability_quantiles_background':np.quantile(probs[~actual],[0,.5,.95,1]).tolist(),
                'threshold':.5,'occupancy_false_positives':int((pred&~actual).sum()),'occupancy_false_negatives':int((~pred&actual).sum()),
                'mean_iou_on_actual_nonempty':float(((pred&actual).sum(1)/np.maximum(union,1))[nonempty].mean()),'empty_frame_all_empty_accuracy':float((~pred[~nonempty].any(1)).mean()),
                'birth_cells':int(born.sum()),'missed_birth_cells':int((born&~pred).sum()),'persistence_cells':int((current&actual).sum()),'missed_persistence_cells':int((current&actual&~pred).sum()),
                'removal_cells':int(removed.sum()),'retained_removed_cells':int((removed&pred).sum()),
                'event_false_positive':[int((events[:,i]&~data['events'][:,i].astype(bool)).sum()) for i in range(7)],
                'event_false_negative':[int((~events[:,i]&data['events'][:,i].astype(bool)).sum()) for i in range(7)],
                'collision_motion_contradiction':float((events[:,0]&(motion!=4)).mean()),'pickup_delivery_contradiction':float((events[:,1]&events[:,2]).mean()),
                'carrying_event_contradiction':float((events[:,3]!=(((data['context'][:,0]>.5)|events[:,1])&~events[:,2])).mean()),
                'reward_event_mae':float(np.abs(reward-(-.1-5*events[:,0]+events[:,1]+10*events[:,2])).mean()),'termination_progress_contradiction':float((events[:,5]!=events[:,4]).mean())})
    c.exclusive(c.OUT/'historical_diagnosis.json',{'rows':rows,'history_evidence':history_evidence,'intervention_source':'Training/development only; old evaluation is historical inspected evidence.',
        'ordering':'Canonical expiry -> exogenous birth -> action/collision -> pickup or delivery -> success/timeout. Public full-information rules matched original references; no target-ordering defect established.',
        'information':'Original full-information grid lifetimes and next scheduled birth are sufficient for one-step targets. Partial future births/lifetimes are absent. Old clock-fixed births are not a natural anticipation benchmark.',
        'decision':'Foreground threshold collapse and contradictory independent heads support residual occupancy plus shared mechanics; do not attribute every failure uniquely to imbalance.'})
    c.emit(phase='diagnosis_complete',rows=len(rows),foreground_prevalence=rows[0]['foreground_prevalence'])

class EventModel(nn.Module):
    def __init__(self):
        super().__init__();self.gru=nn.GRU(5,16,batch_first=True);self.head=nn.Sequential(nn.Linear(16,16),nn.ReLU(),nn.Linear(16,2))
    def forward(self,history,valid,static):
        n=len(history);occ=history.reshape(n,4,36).permute(0,2,1);s=static.reshape(n,36)
        free=(1-s).mean(1)[:,None,None].expand(n,36,4)
        features=torch.stack([occ,valid[:,None,:].expand(n,36,4),s[:,:,None].expand(n,36,4),free,torch.arange(4,dtype=history.dtype)[None,None,:].expand(n,36,4)/3],dim=-1)
        _,latent=self.gru(features.reshape(n*36,4,5));return self.head(latent[0]).reshape(n,36,2)

def prepare():
    c.preserve();c.OUT.mkdir(parents=True,exist_ok=True)
    p={'version':'partial_residual_temporal_v1','state_contract':VERSION,'history':4,'seeds':list(c.SEEDS),'model':'Per-cell shared GRU(5,16), MLP16->16->2 birth/removal logits; exogenous events do not consume candidate actions',
        'parameters':sum(v.numel() for v in EventModel().parameters()),'new_configurations':1,'data_rows':{'train':20000,'development':5000,'evaluation':5000},
        'data':'New partial6x6 one-task scenarios, horizon40, Bernoulli0.08 independent births/step at uniform nonstatic cell, lifetime uniform2..4; no predictability hints. Original30k transitions reused for diagnosis/full-rule checks and old-model reference only.',
        'training':{'epochs':30,'batch_size':256,'learning_rate':.001,'patience':5,'minimum_improvement':.00001,
            'loss':'Conditional proper BCE on visible births among free empty cells + conditional proper BCE removals among occupied cells, equal head weights; train-frequency bias initialization. No positive reweighting that changes probability optimum.',
            'selection':'Development balanced conditional Brier, earliest improvement; training/development only'},
        'baselines':['state persistence','public partial-rule occupancy persistence + exact mechanics','training empirical constant birth/removal frequencies','training empirical occupancy-age removal hazard','reused wm_public_v1 on compatible partial one-step inputs','privileged canonical reference only'],
        'environment_acceptance':{'balanced_brier_gain_vs_constant':.05,'balanced_brier_gain_vs_age_hazard':.02,'removal_ece_max':.08,'birth_ece_max':.01,'all_three_seeds':True},
        'reconstruction_gate':'Exact reference-occupancy replay: all observed fields/reward/events equal canonical transitions; zero invalid/inconsistent states',
        'multistep_gate':{'horizon1_position':.98,'horizon10_position':.90,'horizon10_reward_mae':1.5,'horizon10_termination_error':.10,'invalid_rate':0.,'occupancy_brier_vs_age_hazard_factor':1.02},
        'rollouts':{'cases':40,'warmup':3,'horizons':[1,3,5,10],'particles':16,'point':'Threshold0.5 residual changes; at most1 visible birth (argmax) per step',
            'sampling':'One categorical visible birth with probability min(sum cell probabilities,1); independent conditional removal Bernoulli; static cells excluded; fixed seed per case/method. After initialization only predicted histories/states enter forecasts.'},
        'mpc':{'horizon':3,'candidates':125,'missions':24,'horizon_steps':40,'controllers':['astar','greedy','public_rule_mpc'],
            'learned_gate':'Only if reference reconstruction + multi-step + learned environmental value gates pass',
            'public_reference':'Explicitly authorized separate classical public-rule MPC after reconstruction passes, even if learned prediction fails',
            'cost':'-.1 time,-5 collision,+1pickup,+10delivery, terminal -0.2 remaining public static BFS mission distance; no simulator lookahead'},
        'frozen_banks':{'rollout':[{'index':i,'sha256':scenario_fingerprint(scene(i,'rollout'))} for i in range(50000,50040)],
            'planning':[{'index':i,'sha256':scenario_fingerprint(scene(i,'planning'))} for i in range(60000,60024)]},
        'caps':{**c.CAPS,'learning_wall_seconds':7200},'dependency_lock_sha256':c.sha256(c.ROOT/'requirements.lock.txt'),'source_hashes':c.sources()}
    c.exclusive(c.OUT/'protocol.json',p);c.exclusive(c.OUT/'protocol_digest.json',{'sha256':c.sha256(c.OUT/'protocol.json')});c.exclusive(c.OUT/'budget.json',{'tasks':[]})
    c.emit(phase='frozen',parameters=p['parameters'],new_configurations=1)

def scene(index,role):
    seed=12300000+index;rng=np.random.default_rng(seed);row=int(rng.integers(1,3));gap=int(rng.integers(6));h=40
    walls=() if index%5==0 else tuple((row,c) if index%2 else (c,row) for c in range(6) if c!=gap)
    free=[(r,c) for r in range(6) for c in range(6) if (r,c) not in walls];a,b,d=[free[int(i)] for i in rng.choice(len(free),3,replace=False)]
    events=tuple(DynamicEvent(t,free[int(rng.integers(len(free)))],int(rng.integers(2,5))) for t in range(1,h+1) if rng.random()<.08)
    return Scenario(f'phase3b-{role}-{seed}',(6,6),a,walls,(Task('t0','i0',b,d,3),),h,seed,events,'partial',ScenarioRole.TRAINING if role=='train' else ScenarioRole.VALIDATION,operating_mode='benchmark')

def blocked_keys():
    seen=forbidden_geometries()
    for row in c.read(c.ROOT/'scenarios/phase2_v1/manifest.json')['entries']:
        if row['role'] in ('final_id','distribution_shift'):seen.add(symmetry_key(load_scenario(c.ROOT/'scenarios/phase2_v1'/row['path'])))
    for role in ('train','development','evaluation','partial_evaluation'):
        path=c.ROOT/f'runs/phase2f/world_{role}.scenarios.json'
        seen.update(row['symmetry_key'] for row in c.read(path))
    return seen

def collect():
    p=c.protocol();seen=blocked_keys();manifest={};index=0
    for role,maximum in p['data_rows'].items():
        ticket=c.Ticket('data_'+role,'collection',maximum);records={k:[] for k in ('history','valid','previous_actions','grid','context','tasks','next_grid','next_context','next_tasks','action','reward','terminated','timeout','collision','pickup','delivery','scenario_index','step')};scenes=[]
        while len(records['action'])<maximum:
            s=scene(index,role);index+=1;key=symmetry_key(s)
            if key in seen:continue
            seen.add(key);env=ManufacturingEnv(scenario=s);obs,_=env.reset();history=np.zeros((4,6,6),np.uint8);history[-1]=obs['grid'][:,:,1];valid=np.array([0,0,0,1],np.uint8);actions=np.full(3,-1,np.int8)
            agent=RuleBasedAgent() if index%5 in (0,1) else TrivialController('random' if index%5 in (2,3) else 'greedy',s.seed)
            try:
                while len(records['action'])<maximum:
                    a=int(agent.act(obs));nxt,reward,term,trunc,info=env.step(a)
                    values=dict(history=history.copy(),valid=valid.copy(),previous_actions=actions.copy(),grid=obs['grid'],context=obs['context'],tasks=obs['tasks'],next_grid=nxt['grid'],next_context=nxt['context'],next_tasks=nxt['tasks'],action=a,reward=reward,terminated=term,timeout=trunc,collision=info['collision'],pickup=info['reward_components']['pickup']>0,delivery=info['reward_components']['delivery']>0,scenario_index=index-1,step=env.step_count-1)
                    for k,v in values.items():records[k].append(v)
                    history=np.concatenate([history[1:],nxt['grid'][None,:,:,1]],0);valid=np.r_[valid[1:],1];actions=np.r_[actions[1:],a];obs=nxt
                    if term or trunc:break
                scenes.append({'index':index-1,'scenario':s.to_dict(),'symmetry_key':key,'behavior':agent.name})
            finally:env.close()
        packed={k:np.asarray(v,dtype=np.float32 if k in ('context','tasks','next_context','next_tasks','reward') else np.int32 if k in ('scenario_index','step','action') else np.int8 if k=='previous_actions' else np.uint8) for k,v in records.items()}
        path=c.RAW/f'{role}.npz';np.savez_compressed(path,**packed);c.exclusive(path.with_suffix('.scenarios.json'),scenes);ticket.finish(maximum,path)
        manifest[role]={'file':path.relative_to(c.ROOT).as_posix(),'sha256':c.sha256(path),'rows':maximum,'scenarios':len(scenes)};c.emit(phase='data',role=role,rows=maximum)
    c.exclusive(c.OUT/'dataset.json',{'roles':manifest,'temporal_windows_same_scenario_role':True,'mode':'partial','new_visible_change_targets':'Birth=next occupied/current empty; removal=current occupied/next empty. Invisible births onto already-occupied cells are latent and can extend occupancy.'})

def load(role):
    entry=c.read(c.OUT/'dataset.json')['roles'][role];assert c.sha256(c.ROOT/entry['file'])==entry['sha256']
    with np.load(c.ROOT/entry['file'],allow_pickle=False) as archive:return {k:archive[k] for k in archive.files}

def ages(history,valid):
    count=np.zeros(history.shape[:1]+(6,6),np.int32);alive=np.ones_like(count,bool)
    for t in range(3,-1,-1):alive&=(history[:,t]>.5)&(valid[:,t,None,None]>.5);count+=alive
    return np.maximum(count-1,0)

def frequencies(data):
    current=data['grid'][:,:,:,1]>.5;future=data['next_grid'][:,:,:,1]>.5;free=data['grid'][:,:,:,0]<.5;empty=free&~current;birth=future&~current;removal=current&~future;age=ages(data['history'],data['valid'])
    rates={'birth':float(birth.sum()/empty.sum()),'removal':float(removal.sum()/current.sum()),'age_removal':[]}
    for a in range(4):
        mask=current&(age==a);rates['age_removal'].append(float((removal&mask).sum()/max(1,mask.sum())))
    return rates

def probabilities(model,history,valid,static):
    with torch.no_grad():return torch.sigmoid(model(torch.as_tensor(history,dtype=torch.float32),torch.as_tensor(valid,dtype=torch.float32),torch.as_tensor(static,dtype=torch.float32))).numpy().reshape(-1,6,6,2)

def event_scores(prob,data):
    from ..phase2f.model import binary_metrics
    current=data['grid'][:,:,:,1]>.5;future=data['next_grid'][:,:,:,1]>.5;free=data['grid'][:,:,:,0]<.5;masks=[free&~current,current]
    targets=[future&~current,current&~future];result={}
    for i,name in enumerate(('birth','removal')):
        p=prob[:,:,:,i][masks[i]];y=targets[i][masks[i]];brier=float(np.square(p-y).mean());ece=0
        for low in np.linspace(0,.9,10):
            selected=(p>=low)&(p<low+.1+1e-8)
            if selected.any():ece+=selected.mean()*abs(p[selected].mean()-y[selected].mean())
        result[name]={**binary_metrics(p>=.5,y),'brier':brier,'ece':float(ece),'probability_mean':float(p.mean())}
    result['balanced_brier']=(result['birth']['brier']+result['removal']['brier'])/2
    return result

def baseline_prob(data,rates,kind):
    prob=np.zeros((len(data['action']),6,6,2),np.float32)
    if kind=='persistence':return prob
    prob[:,:,:,0]=rates['birth'];prob[:,:,:,1]=rates['removal']
    if kind=='age_hazard':prob[:,:,:,1]=np.asarray(rates['age_removal'])[ages(data['history'],data['valid'])]
    return prob

def train():
    p=c.protocol();train=load('train');dev=load('development');rates=frequencies(train);c.exclusive(c.OUT/'frequency_baselines.json',rates);manifests=[]
    h=torch.tensor(train['history'],dtype=torch.float32);valid=torch.tensor(train['valid'],dtype=torch.float32);static=torch.tensor(train['grid'][:,:,:,0],dtype=torch.float32)
    current=torch.tensor(train['grid'][:,:,:,1].reshape(-1,36)>.5);future=torch.tensor(train['next_grid'][:,:,:,1].reshape(-1,36)>.5);free=~static.reshape(-1,36).bool()
    masks=[free&~current,current];targets=[(future&~current).float(),(current&~future).float()]
    for seed in c.SEEDS:
        ticket=c.Ticket('train_'+str(seed),'collection',0);torch.manual_seed(seed);model=EventModel();prior=torch.tensor([rates['birth'],rates['removal']]).clamp(.00001,.99999)
        with torch.no_grad():model.head[-1].bias.copy_(torch.logit(prior))
        optimizer=torch.optim.Adam(model.parameters(),lr=.001);generator=torch.Generator().manual_seed(seed);best=float('inf');wait=updates=0;curve=[];started=time.perf_counter();cpu=time.process_time();path=c.RAW/f'event_model_{seed}.pt'
        for epoch in range(1,31):
            consumed=sum(r.get('learning_wall_seconds',0) for r in c.read(c.OUT/'budget.json')['tasks'])+time.perf_counter()-started
            if consumed>=7200:raise RuntimeError('Aggregate learning wall limit')
            for idx in torch.randperm(len(h),generator=generator).split(256):
                optimizer.zero_grad();out=model(h[idx],valid[idx],static[idx]);loss=0
                for head in range(2):
                    value=nn.functional.binary_cross_entropy_with_logits(out[:,:,head],targets[head][idx],reduction='none');mask=masks[head][idx];loss=loss+(value*mask).sum()/mask.sum().clamp_min(1)
                loss.backward();assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in model.parameters());optimizer.step();updates+=1
            pred=[]
            for start in range(0,len(dev['action']),512):pred.append(probabilities(model,dev['history'][start:start+512],dev['valid'][start:start+512],dev['grid'][start:start+512,:,:,0]))
            score=event_scores(np.concatenate(pred),dev)['balanced_brier'];curve.append({'epoch':epoch,'development_balanced_brier':score,'updates':updates})
            if score<best-.00001:best=score;best_epoch=epoch;wait=0;torch.save(model.state_dict(),path)
            else:wait+=1
            if epoch%10==0:c.emit(phase='training',seed=seed,epoch=epoch,development_brier=round(score,5))
            if wait>=5:break
        record={'seed':seed,'file':path.relative_to(c.ROOT).as_posix(),'sha256':c.sha256(path),'epochs':len(curve),'selected_epoch':best_epoch,'updates':updates,'learning_wall_seconds':time.perf_counter()-started,'learning_cpu_seconds':time.process_time()-cpu,'parameters':sum(v.numel() for v in model.parameters()),'protocol_sha256':c.sha256(c.OUT/'protocol.json')}
        c.exclusive(path.with_suffix('.manifest.json'),record);c.exclusive(path.with_suffix('.curve.json'),curve);ticket.finish(0,path,learning_wall_seconds=record['learning_wall_seconds']);manifests.append(record)
    c.exclusive(c.OUT/'models.json',manifests)

def model_for(entry):
    assert c.sha256(c.ROOT/entry['file'])==entry['sha256'];model=EventModel();model.load_state_dict(torch.load(c.ROOT/entry['file'],map_location='cpu',weights_only=True));model.eval();return model
