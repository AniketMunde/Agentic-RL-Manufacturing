"""wm_public_v1: one-step prediction; no autoregressive reconstruction contract."""
import numpy as np
import torch
from torch import nn
from .legal import DELTAS

EVENTS=('collision','pickup','delivery','carrying','task_complete','terminated','timeout')
SCHEMA={'version':'wm_public_v1','grid_shape':[6,6,8],'context_size':22,'actions':5,
    'context':'8 original context +9 task features +4 next known scheduled birth + horizon/80',
    'outputs':'motion5; binary collision/pickup/delivery/carrying/task_complete/terminated/timeout; next dynamic occupancy36; external reward/10',
    'partial':'Public lifetime/schedule remain absent; no hidden events reconstructed in inputs',
    'multistep':'Not supported: independent heads do not define a validated autoregressive observation/state reconstruction'}

def encode(obs):
    if obs['grid'].shape!=(6,6,8) or obs['tasks'].shape!=(1,9):raise ValueError('World model requires 6x6, one-task public observations')
    horizon=len(obs['schedule']);step=int(round(float(obs['context'][5])*horizon))
    birth=obs['schedule'][step] if step<horizon else np.zeros(4,np.float32)
    if obs['context'][6]<.5:birth=np.zeros(4,np.float32)
    context=np.concatenate([obs['context'],obs['tasks'].reshape(-1),birth,[horizon/80.]]).astype(np.float32)
    return obs['grid'].astype(np.float32),context

class WorldModel(nn.Module):
    def __init__(self,action_conditioned=True):
        super().__init__();self.action_conditioned=action_conditioned
        self.spatial=nn.Sequential(nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,16,3,padding=1),nn.ReLU(),nn.Flatten())
        self.context=nn.Sequential(nn.Linear(22,32),nn.ReLU())
        self.fusion=nn.Sequential(nn.Linear(576+32+5,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU())
        self.head=nn.Linear(64,49)
    def forward(self,grid,context,action):
        onehot=torch.nn.functional.one_hot(action.long(),5).float()
        if not self.action_conditioned:onehot=torch.zeros_like(onehot)
        latent=self.fusion(torch.cat([self.spatial(grid.permute(0,3,1,2)),self.context(context),onehot],dim=1))
        return self.head(latent)

def decode(output):
    value=output.detach().cpu().numpy()
    return {'motion':value[:,:5].argmax(1),'events':value[:,5:12]>=0,'occupancy':value[:,12:48]>=0,'reward':value[:,48]*10,
        'event_probabilities':torch.sigmoid(output[:,5:12]).detach().cpu().numpy()}

def baseline(data,kinematic=False):
    grid=data['grid'];context=data['context'];n=len(grid)
    motion=np.full(n,4,np.int64);events=np.zeros((n,7),bool);occ=grid[:,:,:,1].reshape(n,36)>.5;reward=np.full(n,-.1)
    events[:,3]=context[:,0]>.5;events[:,4]=context[:,1]>.5
    if not kinematic:return dict(motion=motion,events=events,occupancy=occ,reward=reward)
    occ=occ.copy()
    for i,(g,x,a) in enumerate(zip(grid,context,data['action'])):
        robot=tuple(np.argwhere(g[:,:,3]>.5)[0]);horizon=int(round(float(x[21])*80))
        dynamic=(g[:,:,1]>.5).copy()
        if x[6]>.5:
            dynamic &= g[:,:,2]>0
            if x[17]>.5:dynamic[int(round(float(x[18])*5)),int(round(float(x[19])*5))]=True
        occ[i]=dynamic.reshape(-1);dr,dc=DELTAS[int(a)];target=(robot[0]+dr,robot[1]+dc)
        collision=not(0<=target[0]<6 and 0<=target[1]<6) or target!=robot and (g[target[0],target[1],0]>.5 or dynamic[target])
        if collision:target=robot
        else:motion[i]=a
        pickup=tuple(np.rint(x[8:10]*5).astype(int));dropoff=tuple(np.rint(x[10:12]*5).astype(int));carrying=x[0]>.5;complete=x[1]>.5
        pick=not carrying and not complete and target==pickup;delivery=carrying and not complete and target==dropoff
        events[i]=[collision,pick,delivery,(carrying or pick) and not delivery,complete or delivery,complete or delivery,x[2]*horizon<=1.00001 and not(complete or delivery)]
        reward[i]=-.1-5*collision+pick+10*delivery
    return dict(motion=motion,events=events,occupancy=occ,reward=reward)

def predict(model,grid,context,action):
    with torch.no_grad():return decode(model(torch.as_tensor(grid[None]),torch.as_tensor(context[None]),torch.tensor([action])))

def binary_metrics(predicted,actual):
    tp=int(np.sum(predicted&actual));fp=int(np.sum(predicted&~actual));fn=int(np.sum(~predicted&actual))
    precision=tp/max(1,tp+fp);recall=tp/max(1,tp+fn)
    return {'prevalence':float(np.mean(actual)),'positives':int(actual.sum()),'precision':precision,'recall':recall,'f1':2*precision*recall/max(1e-12,precision+recall),
        'accuracy':float(np.mean(predicted==actual))}

def metrics(prediction,data):
    events=data['events'].astype(bool);occ=data['occupancy'].astype(bool)
    union=np.logical_or(prediction['occupancy'],occ).sum();intersection=np.logical_and(prediction['occupancy'],occ).sum()
    robot=np.argmax(data['grid'][:,:,:,3].reshape(-1,36),axis=1);r=robot//6;c=robot%6;delta=np.asarray(DELTAS)[prediction['motion']]
    nr=r+delta[:,0];nc=c+delta[:,1];bounds=(nr<0)|(nr>=6)|(nc<0)|(nc>=6)
    invalid=bounds|((~bounds)&(data['grid'][np.arange(len(r)),nr.clip(0,5),nc.clip(0,5),0]>.5))
    event_scores={name:binary_metrics(prediction['events'][:,i],events[:,i]) for i,name in enumerate(EVENTS)}
    return {'examples':len(r),'position_accuracy':float(np.mean(prediction['motion']==data['motion'])),
        'displacement_error_l1':float(np.abs(np.asarray(DELTAS)[prediction['motion']]-np.asarray(DELTAS)[data['motion']]).sum(1).mean()),
        'events':event_scores,'dynamic_occupancy_iou':float(intersection/union) if union else 1.,
        'dynamic_cell_prevalence':float(occ.mean()),'dynamic_occupancy_nonempty_frames':int(occ.any(1).sum()),
        'reward_mae':float(np.abs(prediction['reward']-data['reward']).mean()),'invalid_predicted_position_rate':float(invalid.mean()),
        'collision_motion_inconsistency':float(np.mean(prediction['events'][:,0]&(prediction['motion']!=4))),
        'pickup_delivery_simultaneous_rate':float(np.mean(prediction['events'][:,1]&prediction['events'][:,2])),
        'termination_progress_inconsistency':float(np.mean(prediction['events'][:,5]!=prediction['events'][:,4]))}

def conditioning(prediction,data):
    assert len(data['action'])%5==0
    truth=data['motion'].reshape(-1,5);guess=prediction['motion'].reshape(-1,5)
    changed=np.any(guess!=guess[:,:1],axis=1);sensitive=np.any(truth!=truth[:,:1],axis=1)
    exact=np.all(guess==truth,axis=1)
    scores={'counterfactual_groups':len(truth),'action_sensitive_groups':int(sensitive.sum()),
        'changed_motion_predictions_on_sensitive_groups':float(changed[sensitive].mean()),'all_five_motion_predictions_correct':float(exact.mean())}
    for i,name in enumerate(('collision','pickup','delivery')):
        true=data['events'][:,i].reshape(-1,5);pred=prediction['events'][:,i].reshape(-1,5);relevant=np.any(true!=true[:,:1],axis=1)
        scores[name+'_action_sensitive_groups']=int(relevant.sum());scores[name+'_all_five_correct']=float(np.all(pred[relevant]==true[relevant],axis=1).mean()) if relevant.any() else None
    return scores
