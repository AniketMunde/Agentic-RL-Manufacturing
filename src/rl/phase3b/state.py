from dataclasses import dataclass,replace
import numpy as np
from ...env.transition import advance_dynamic,mechanics

VERSION='public_transition_v2'

@dataclass(frozen=True)
class PublicTask:
    pickup:tuple
    dropoff:tuple
    priority:int
    status:str

@dataclass(frozen=True)
class PublicState:
    shape:tuple
    robot:tuple
    static:frozenset
    dynamic:frozenset
    tasks:tuple
    index:int
    step:int
    horizon:int
    budget:int
    mode:str='partial'
    expiries:tuple=()
    schedule:tuple=()
    @property
    def terminated(self):return self.index==len(self.tasks)
    @property
    def timeout(self):return self.step>=self.budget and not self.terminated
    @property
    def done(self):return self.terminated or self.timeout
    def validate(self):
        assert 0<=self.robot[0]<self.shape[0] and 0<=self.robot[1]<self.shape[1]
        assert self.robot not in self.static and not self.dynamic&self.static
        assert all(0<=r<self.shape[0] and 0<=c<self.shape[1] for r,c in self.dynamic)
        assert 0<=self.step<=self.budget<=self.horizon
        assert 0<=self.index<=len(self.tasks)
        for i,t in enumerate(self.tasks):
            assert t.status in (('completed',) if i<self.index else ('pending','picked') if i==self.index else ('pending',))
        return True
    @classmethod
    def from_observation(cls,obs):
        g=obs['grid'];h=len(obs['schedule']);shape=g.shape[:2];scale=np.array(shape)-1;ctx=obs['context'];step=int(round(float(ctx[5])*h))
        robot=tuple(map(int,np.argwhere(g[:,:,3]>.5)[0]));static=frozenset(map(tuple,np.argwhere(g[:,:,0]>.5)));dynamic=frozenset(map(tuple,np.argwhere(g[:,:,1]>.5)))
        tasks=[]
        for row in obs['tasks']:
            status='completed' if row[7]>.5 else 'picked' if row[6]>.5 else 'pending'
            tasks.append(PublicTask(tuple(np.rint(row[:2]*scale).astype(int)),tuple(np.rint(row[2:4]*scale).astype(int)),int(round(float(row[4])*3)),status))
        index=sum(t.status=='completed' for t in tasks);full=ctx[6]>.5
        expiries=tuple((p,step+int(round(float(g[p[0],p[1],2])*h))) for p in sorted(dynamic)) if full else ()
        schedule=tuple((i+1,tuple(np.rint(row[1:3]*scale).astype(int)),int(round(float(row[3])*h))) for i,row in enumerate(obs['schedule']) if row[0]>.5) if full else ()
        result=cls(shape,robot,static,dynamic,tuple(tasks),index,step,h,step+int(round(float(ctx[2])*h)),'full' if full else 'partial',expiries,schedule);result.validate();return result
    def observation(self):
        rows,cols=self.shape;g=np.zeros((rows,cols,8),np.float32);scale=np.array(self.shape)-1
        for p in self.static:g[p[0],p[1],0]=1
        expiry=dict(self.expiries)
        for p in self.dynamic:
            g[p[0],p[1],1]=1
            if self.mode=='full':g[p[0],p[1],2]=max(0,expiry[p]-self.step)/self.horizon
        g[self.robot[0],self.robot[1],3]=1;features=[]
        for i,t in enumerate(self.tasks):
            features.append([*(np.array(t.pickup)/scale),*(np.array(t.dropoff)/scale),t.priority/3,t.status=='pending',t.status=='picked',t.status=='completed',i==self.index])
            if t.status=='pending':g[t.pickup[0],t.pickup[1],7]=1
        active=self.tasks[self.index] if not self.terminated else None
        if active:
            g[active.pickup[0],active.pickup[1],4]=1;g[active.dropoff[0],active.dropoff[1],5]=1
            goal=active.dropoff if active.status=='picked' else active.pickup;g[goal[0],goal[1],6]=1
        n=len(self.tasks);ctx=np.array([bool(active and active.status=='picked'),self.index/n,max(0,self.budget-self.step)/self.horizon,
            active.priority/3 if active else 0,self.index/n,self.step/self.horizon,self.mode=='full',(n-self.index)/n],np.float32)
        schedule=np.zeros((self.horizon,4),np.float32)
        if self.mode=='full':
            for step,p,lifetime in self.schedule:
                if step>self.step:schedule[step-1]=[1,p[0]/(rows-1),p[1]/(cols-1),lifetime/self.horizon]
        return {'grid':g,'context':ctx,'tasks':np.asarray(features,np.float32),'schedule':schedule}

def reconstruct(state,action,next_dynamic=None):
    """No simulator calls. Optional occupancy is a forecast, or an explicitly labeled reference in correctness tests."""
    if state.done:return state,dict(reward=0.,collision=False,pickup=False,delivery=False,terminated=state.terminated,timeout=state.timeout)
    step=state.step+1;expiries=state.expiries
    if next_dynamic is None:
        if state.mode=='full':
            birth=next(((p,lifetime) for t,p,lifetime in state.schedule if t==step),None)
            mapping=advance_dynamic(dict(state.expiries),step,birth);dynamic=frozenset(mapping);expiries=tuple(sorted(mapping.items()))
        else:dynamic=state.dynamic # public partial-rule persistence reference
    else:
        dynamic=frozenset(next_dynamic)
        if state.mode=='full':raise ValueError('Learned occupancy is defined only for the partial contract')
    if dynamic&state.static:raise ValueError('Predicted occupancy intersects a static obstacle')
    task=state.tasks[state.index]
    outcome=mechanics(state.shape,state.robot,state.static,dynamic,action,task.status,task.pickup,task.dropoff,state.index,len(state.tasks),step,state.budget)
    tasks=list(state.tasks);tasks[state.index]=replace(task,status=outcome['status'])
    result=replace(state,robot=outcome['position'],dynamic=dynamic,tasks=tuple(tasks),index=outcome['index'],step=step,expiries=expiries)
    result.validate();return result,outcome
