import time
from dataclasses import replace
import numpy as np
from ...env import ManufacturingEnv
from ...utils.path_planning import astar_path
from ..phase2f.model import metrics as mechanics_metrics
from ..phase2f.model import encode as old_encode
from ..phase2f.world import load_model as old_model
from . import common as c
from .state import PublicState,reconstruct
from .study import load,model_for,probabilities,baseline_prob,event_scores,scene

def observation(data,i,next=False):
    prefix='next_' if next else '';return {'grid':data[prefix+'grid'][i].astype(np.float32),'context':data[prefix+'context'][i],'tasks':data[prefix+'tasks'][i],'schedule':np.zeros((40,4),np.float32)}

def occupancy_point(current,prob,static):
    result=current.copy();result[(current>.5)&(prob[:,:,1]>=.5)]=False
    birth=prob[:,:,0].copy();birth[(current>.5)|(static>.5)]=0
    if birth.max()>=.5:result.flat[int(birth.argmax())]=True
    result[static>.5]=False;return result.astype(bool)

def occupancy_sample(current,prob,static,rng):
    result=current.copy().astype(bool);result[(current>.5)&(rng.random((6,6))<prob[:,:,1])]=False
    birth=prob[:,:,0].copy();birth[(current>.5)|(static>.5)]=0;total=float(birth.sum())
    if total>0 and rng.random()<min(total,1):result.flat[int(rng.choice(36,p=birth.reshape(-1)/total))]=True
    result[static>.5]=False;return result

def occupancy_probs(method,history,valid,state,rates,model=None):
    static=np.zeros(state.shape,np.float32)
    for p in state.static:static[p]=1
    if method=='learned':return probabilities(model,history[None],valid[None],static[None])[0]
    dummy={'history':history[None],'valid':valid[None],'action':np.array([4])}
    return baseline_prob(dummy,rates,method)[0]

def forecast(state,action,history,valid,method,rates,model=None,rng=None):
    if state.done:return (*reconstruct(state,action),history.copy(),valid.copy(),np.zeros((6,6,2)))
    probability=occupancy_probs(method,history,valid,state,rates,model);static=np.zeros(state.shape,bool)
    for p in state.static:static[p]=True
    current=history[-1].astype(bool);nxt=occupancy_point(current,probability,static) if rng is None else occupancy_sample(current,probability,static,rng)
    new,outcome=reconstruct(state,action,frozenset(map(tuple,np.argwhere(nxt))))
    return new,outcome,np.concatenate([history[1:],nxt[None]],0),np.r_[valid[1:],1],probability

def evaluation_arrays(data):
    events=np.stack([data['collision'],data['pickup'],data['delivery'],data['next_context'][:,0]>.5,data['next_context'][:,1]>.5,data['terminated'],data['timeout']],1).astype(bool)
    before=data['grid'][:,:,:,3].reshape(-1,36).argmax(1);after=data['next_grid'][:,:,:,3].reshape(-1,36).argmax(1)
    from ...env.transition import DELTAS
    motion=np.asarray([DELTAS.index((int(b//6-a//6),int(b%6-a%6))) for a,b in zip(before,after)])
    return {'grid':data['grid'],'action':data['action'],'motion':motion,'events':events,'occupancy':data['next_grid'][:,:,:,1].reshape(-1,36),'reward':data['reward']}

def one_step(data,prob):
    from ...env.transition import DELTAS
    predictions={k:[] for k in ('motion','events','occupancy','reward')}
    for i,action in enumerate(data['action']):
        state=PublicState.from_observation(observation(data,i));static=data['grid'][i,:,:,0]>.5;current=data['grid'][i,:,:,1]>.5
        nxt=occupancy_point(current,prob[i],static);result,out=reconstruct(state,int(action),frozenset(map(tuple,np.argwhere(nxt))))
        predictions['motion'].append(DELTAS.index((result.robot[0]-state.robot[0],result.robot[1]-state.robot[1])))
        predictions['events'].append([out['collision'],out['pickup'],out['delivery'],result.index<len(result.tasks) and result.tasks[result.index].status=='picked',result.terminated,result.terminated,result.timeout])
        predictions['occupancy'].append(nxt.reshape(-1));predictions['reward'].append(out['reward'])
    values={k:np.asarray(v) for k,v in predictions.items()};score=mechanics_metrics(values,evaluation_arrays(data))
    actual=data['next_grid'][:,:,:,1]>.5;guessed=values['occupancy'].reshape(-1,6,6);union=(actual|guessed).sum((1,2));intersection=(actual&guessed).sum((1,2));nonempty=actual.any((1,2))
    score.update(occupancy_iou_actual_nonempty=float((intersection[nonempty]/np.maximum(union[nonempty],1)).mean()),empty_union_cases=int((union==0).sum()),
        occupancy_false_positive_rate=float((guessed&~actual).sum()/max(1,(~actual).sum())),cross_component_consistency=1.,mechanics_source='Shared canonical pure mechanics; perfect consistency/validity is rule-derived, not neural learning')
    return score

def reconstruction_check(data):
    mismatches=0
    for i in range(len(data['action'])):
        state=PublicState.from_observation(observation(data,i));occupied=frozenset(map(tuple,np.argwhere(data['next_grid'][i,:,:,1]>.5)))
        result,out=reconstruct(state,int(data['action'][i]),occupied);reference=observation(data,i,True);pred=result.observation()
        mismatches+=int(any(not np.allclose(pred[k],reference[k],atol=1e-6) for k in reference) or abs(out['reward']-data['reward'][i])>1e-6 or out['collision']!=bool(data['collision'][i]) or out['terminated']!=bool(data['terminated'][i]) or out['timeout']!=bool(data['timeout'][i]))
    return {'examples':len(data['action']),'mismatches':mismatches,'passed':mismatches==0,'scope':'Reference occupancy injected only for reconstruction correctness. Ordinary prediction/planning never receives future occupancy.'}

def predetermined(s,index):
    robot=s.initial_robot;sequence=[]
    from ...env.transition import DELTAS
    for target in (s.tasks[0].pickup,s.tasks[0].dropoff):
        path=astar_path(s.grid_shape,robot,target,set(s.static_obstacles),set())
        for nxt in path:
            sequence.append(DELTAS.index((nxt[0]-robot[0],nxt[1]-robot[1])));robot=nxt
    if index%4==0:sequence=np.random.default_rng(s.seed+91).integers(0,5,10).tolist()
    return (sequence+[4]*10)[:10]

def rollout_bank():
    from ...scenarios import scenario_fingerprint
    p=c.protocol();ticket=c.Ticket('rollout_references','evaluation',520);cases=[];actual_steps=0
    for j in range(40):
        s=scene(50000+j,'rollout');assert scenario_fingerprint(s)==p['frozen_banks']['rollout'][j]['sha256'];sequence=predetermined(s,j);env=ManufacturingEnv(scenario=s);obs,_=env.reset();history=np.zeros((4,6,6),np.uint8);history[-1]=obs['grid'][:,:,1];valid=np.array([0,0,0,1],np.uint8)
        for _ in range(3):
            obs,*_=env.step(4);actual_steps+=1;history=np.concatenate([history[1:],obs['grid'][None,:,:,1]],0);valid=np.r_[valid[1:],1]
        initial=PublicState.from_observation(obs);states=[];rewards=[];collisions=[];reference=[];done=False
        for action in sequence:
            if done:reward=0.;collision=False
            else:
                obs,reward,t,tr,info=env.step(action);actual_steps+=1;done=t or tr;collision=info['collision']
            public=PublicState.from_observation(obs);states.append(public);rewards.append(float(reward));collisions.append(bool(collision));reference.append(obs['grid'].tolist())
        cases.append({'initial':initial,'history':history,'valid':valid,'actions':sequence,'states':states,'rewards':rewards,'collisions':collisions,'reference_grids':reference,'scenario_seed':s.seed});env.close()
    # Private reference records contain only observed partial states, not schedules or lifetimes.
    import pickle
    path=c.RAW/'rollout_reference.pkl'
    with path.open('xb') as stream:pickle.dump(cases,stream)
    ticket.finish(actual_steps,path);return cases

def multi_step(method,rates,model,cases,seed):
    p=c.protocol();scores={h:[] for h in (1,3,5,10)};ui=[]
    for j,case in enumerate(cases):
        state=case['initial'];history=case['history'].copy();valid=case['valid'].copy();rewards=0.;points=[]
        particles=[(state,history.copy(),valid.copy()) for _ in range(16)];rngs=[np.random.default_rng(seed*100000+j*100+n) for n in range(16)]
        for t,action in enumerate(case['actions']):
            state,out,history,valid,prob=forecast(state,action,history,valid,method,rates,model);rewards+=out['reward'];points.append(state.observation()['grid'].tolist())
            occupancy=[]
            for n,(s,h,v) in enumerate(particles):
                s,o,h,v,_=forecast(s,action,h,v,method,rates,model,rngs[n]);particles[n]=(s,h,v);occupancy.append(h[-1])
            horizon=t+1;truth=case['states'][t];target=truth.observation()['grid'][:,:,1]
            if horizon in scores:
                actual_cumulative=sum(case['rewards'][:horizon]);sample=np.mean(occupancy,axis=0);current=history[-1];union=np.logical_or(current,target).sum()
                scores[horizon].append({'position':state.robot==truth.robot,'occupancy_error':float(np.not_equal(current,target).mean()),'occupancy_iou_nonempty':float(np.logical_and(current,target).sum()/max(1,union)) if target.any() else None,
                    'occupancy_brier':float(np.square(sample-target).mean()),'collision_error':bool(out['collision'])!=case['collisions'][t],
                    'reward_error':abs(rewards-actual_cumulative),'task_progress_match':state.index==truth.index,
                    'termination_error':state.terminated!=truth.terminated,'premature_termination':state.terminated and not truth.terminated,'missed_termination':truth.terminated and not state.terminated,'invalid':not state.validate()})
        if j<4:ui.append({'scenario_seed':case['scenario_seed'],'actions':case['actions'],'initial_grid':case['initial'].observation()['grid'].tolist(),'predicted_grids':points,'actual_grids':case['reference_grids'],'method':method,'seed':seed})
    aggregate={}
    for h,values in scores.items():
        keys=values[0];aggregate[str(h)]={key:float(np.mean([v[key] for v in values if v[key] is not None])) if any(v[key] is not None for v in values) else None for key in keys}
    return aggregate,ui

def run():
    p=c.protocol();data=load('evaluation');rates=c.read(c.OUT/'frequency_baselines.json');reconstruction=reconstruction_check(data);c.exclusive(c.OUT/'reconstruction.json',reconstruction)
    baseline={};rows=[]
    for method in ('persistence','constant','age_hazard'):
        prob=baseline_prob(data,rates,method);baseline[method]={'events':event_scores(prob,data),'mechanics':one_step(data,prob)}
    models=c.read(c.OUT/'models.json')
    for entry in models:
        model=model_for(entry);prob=[]
        for start in range(0,len(data['action']),512):prob.append(probabilities(model,data['history'][start:start+512],data['valid'][start:start+512],data['grid'][start:start+512,:,:,0]))
        prob=np.concatenate(prob);scores=event_scores(prob,data);latencies=[]
        for i in range(110):
            started=time.perf_counter();probabilities(model,data['history'][i:i+1],data['valid'][i:i+1],data['grid'][i:i+1,:,:,0]);elapsed=(time.perf_counter()-started)*1000
            if i>=10:latencies.append(elapsed)
        passed=scores['balanced_brier']<=.95*baseline['constant']['events']['balanced_brier'] and scores['balanced_brier']<=.98*baseline['age_hazard']['events']['balanced_brier'] and scores['birth']['ece']<=.01 and scores['removal']['ece']<=.08
        rows.append({'seed':entry['seed'],'events':scores,'mechanics':one_step(data,prob),'mean_inference_ms':float(np.mean(latencies)),'p95_inference_ms':float(np.quantile(latencies,.95)),'learned_environment_gate':passed})
    # Matched new partial inputs on the old independent-head model; no old retraining.
    old_entries=[e for e in c.read(c.ROOT/'reports/rehabilitation_phase2f/world_checkpoints.json') if e['kind']=='action_conditioned'];old_results=[]
    from ..phase2f.model import decode,metrics
    import torch
    for entry in old_entries:
        model=old_model(entry);grid=[];ctx=[]
        for i in range(len(data['action'])):g,x=old_encode(observation(data,i));grid.append(g);ctx.append(x)
        outputs=[]
        with torch.no_grad():
            for start in range(0,len(grid),256):outputs.append(model(torch.tensor(np.asarray(grid[start:start+256])),torch.tensor(np.asarray(ctx[start:start+256])),torch.tensor(data['action'][start:start+256])))
        old_results.append({'seed':entry['seed'],'metrics':metrics(decode(torch.cat(outputs)),evaluation_arrays(data))})
    multi={};traces=[]
    if reconstruction['passed']:
        cases=rollout_bank()
        for method in ('persistence','constant','age_hazard'):
            score,ui=multi_step(method,rates,None,cases,101);multi[method]=score;traces+=ui
        for entry in models:
            score,ui=multi_step('learned',rates,model_for(entry),cases,entry['seed']);multi['learned_'+str(entry['seed'])]=score
            if entry['seed']==101:traces+=ui
        for row in rows:
            score=multi['learned_'+str(row['seed'])];last=score['10'];row['multistep_gate']=score['1']['position']>=.98 and last['position']>=.90 and last['reward_error']<=1.5 and last['termination_error']<=.1 and last['invalid']==0 and last['occupancy_brier']<=1.02*multi['age_hazard']['10']['occupancy_brier']
    c.exclusive(c.RAW/'ui_rollouts.json',traces)
    result={'baselines':baseline,'learned':rows,'old_model_matched_partial':old_results,'reconstruction':reconstruction,'multistep':multi,
        'learned_environment_accepted':all(r['learned_environment_gate'] for r in rows),'learned_mpc_permitted':reconstruction['passed'] and all(r.get('multistep_gate',False) and r['learned_environment_gate'] for r in rows),
        'interpretation':'Known mechanics and consistency are rule-derived. Independent random future births have no observable location/timing signal; calibrated probability is the objective. Occupancy age carries removal information; age-hazard baseline is a strong public-data comparator.',
        'old_phase3a_status':'FAILED; preserved. Previously inspected results are not untouched confirmation.'}
    c.exclusive(c.OUT/'metrics.json',result);c.emit(phase='evaluated',reconstruction=reconstruction['passed'],learned_environment=result['learned_environment_accepted'],learned_mpc_permitted=result['learned_mpc_permitted'])
