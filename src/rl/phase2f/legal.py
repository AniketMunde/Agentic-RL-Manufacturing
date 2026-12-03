"""Public-observation legality only; no paths, expert labels or hidden events."""
import numpy as np
import torch
from ...domain import ControllerAction

DELTAS=((-1,0),(1,0),(0,-1),(0,1),(0,0))

def legal_actions(obs):
    grid=obs['grid'];robot=tuple(np.argwhere(grid[:,:,3]>.5)[0]);blocked=set(map(tuple,np.argwhere(grid[:,:,0]>.5)))
    dynamic=set(map(tuple,np.argwhere(grid[:,:,1]>.5)))
    if obs['context'][6]>.5:
        dynamic={p for p in dynamic if grid[p[0],p[1],2]>0}
        horizon=len(obs['schedule']);step=int(round(float(obs['context'][5])*horizon))
        if step<horizon and obs['schedule'][step,0]>.5:
            birth=obs['schedule'][step];dynamic.add((int(round(float(birth[1])*(grid.shape[0]-1))),int(round(float(birth[2])*(grid.shape[1]-1)))))
    mask=[]
    for dr,dc in DELTAS:
        target=(robot[0]+dr,robot[1]+dc)
        mask.append(0<=target[0]<grid.shape[0] and 0<=target[1]<grid.shape[1] and (target==robot or target not in blocked|dynamic))
    return np.asarray(mask,dtype=bool)

class Policy:
    def __init__(self,model,masked=False):self.model,self.masked=model,masked
    def reset(self):pass
    def act(self,obs):
        if not self.masked:return ControllerAction(int(np.asarray(self.model.predict(obs,deterministic=True)[0]).item()))
        with torch.no_grad():
            tensor,_=self.model.policy.obs_to_tensor(obs);scores=self.model.policy.get_distribution(tensor).distribution.logits[0].clone()
            scores[~torch.from_numpy(legal_actions(obs))]=-torch.inf
        return ControllerAction(int(scores.argmax()))
