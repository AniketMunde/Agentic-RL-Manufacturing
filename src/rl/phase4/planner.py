import time
import numpy as np
from ...domain import ControllerAction
from ..phase3b.state import PublicState,reconstruct
from ..phase3b.study import baseline_prob
from ..phase3b.evaluate import occupancy_sample
from ..phase3b.planning import remaining

HORIZON=3
PARTICLES=16
RISK_COEFFICIENT=5.

def environmental_futures(history,valid,static,rates,seed):
    """Exogenous futures share no simulator RNG, schedules, lifetimes or candidate actions."""
    rng=np.random.default_rng(seed);futures=[]
    for particle in range(PARTICLES):
        h=history.copy();v=valid.copy();future=[]
        for depth in range(HORIZON):
            data={'history':h[None],'valid':v[None],'action':np.array([4])};prob=baseline_prob(data,rates,'age_hazard')[0]
            nxt=occupancy_sample(h[-1].astype(bool),prob,static,rng);future.append(frozenset(map(tuple,np.argwhere(nxt))))
            h=np.concatenate([h[1:],nxt[None]],0);v=np.r_[v[1:],1]
        futures.append(future)
    return futures

class ParticlePlanner:
    def __init__(self,rates,public_seed,risk_coefficient=0.,deadline=float('inf')):
        if risk_coefficient not in (0.,RISK_COEFFICIENT):raise ValueError('Only frozen risk objectives are supported')
        self.rates=rates;self.public_seed=int(public_seed);self.risk_coefficient=float(risk_coefficient);self.deadline=deadline
        self.history=[];self.plans=[];self.calls=0;self.elapsed=[]
    def reset(self):pass # recovery preserves actual observation history
    def act(self,obs):
        started=time.perf_counter()
        if started>=self.deadline:raise RuntimeError('Planning benchmark wall budget reached')
        state=PublicState.from_observation(obs)
        if state.mode!='partial' or state.shape!=(6,6):raise ValueError('Probabilistic planner requires partial6x6 public observations')
        self.history.append(obs['grid'][:,:,1].copy());self.history=self.history[-4:]
        history=np.zeros((4,6,6),np.uint8);history[-len(self.history):]=self.history;valid=np.r_[np.zeros(4-len(self.history)),np.ones(len(self.history))]
        sample_seed=self.public_seed*10007+state.step*17+440021
        futures=environmental_futures(history,valid,obs['grid'][:,:,0]>.5,self.rates,sample_seed)
        costs=np.empty((PARTICLES,125));risks=np.zeros((PARTICLES,125),bool);first=np.zeros_like(risks);paths=np.empty((PARTICLES,125,3,2),np.int16)
        sequences=None
        for particle,future in enumerate(futures):
            nodes=[(state,(),0.,False,False,[])]
            for depth in range(HORIZON):
                following=[]
                for current,sequence,cost,collision,first_collision,path in nodes:
                    for action in range(5):
                        nxt,out=reconstruct(current,action,future[depth]);self.calls+=1
                        following.append((nxt,sequence+(action,),cost-out['reward'],collision or out['collision'],out['collision'] if depth==0 else first_collision,path+[nxt.robot]))
                nodes=following
                if time.perf_counter()>=self.deadline:raise RuntimeError('Planning benchmark wall budget reached')
            if sequences is None:sequences=[node[1] for node in nodes]
            for i,(last,sequence,cost,collision,fc,path) in enumerate(nodes):costs[particle,i]=cost+.2*remaining(last);risks[particle,i]=collision;first[particle,i]=fc;paths[particle,i]=path
        expected=costs.mean(0);risk=risks.mean(0);scores=expected+self.risk_coefficient*risk
        self._diagnostic_scores=(expected.copy(),risk.copy(),scores.copy())
        # Stable lexicographic tie-break follows the fixed action-order enumeration.
        selected=int(np.flatnonzero(scores<=scores.min()+1e-9)[0]);order=sorted(range(125),key=lambda i:(round(float(scores[i]),9),sequences[i]))[:5]
        def candidate(i):
            modal=[]
            for t in range(3):
                unique,counts=np.unique(paths[:,i,t],axis=0,return_counts=True);modal.append(unique[int(counts.argmax())].astype(int).tolist())
            return {'sequence':list(sequences[i]),'objective':float(scores[i]),'expected_external_and_terminal_cost':float(expected[i]),
                'collision_probability_horizon':float(risk[i]),'collision_probability_first_action':float(first[:,i].mean()),'predicted_modal_path':modal}
        probability=[]
        for t in range(3):
            grid=np.zeros((6,6))
            for future in futures:
                for cell in future[t]:grid[cell]+=1/PARTICLES
            probability.append(grid.tolist())
        elapsed=(time.perf_counter()-started)*1000;self.elapsed.append(elapsed)
        chosen=candidate(selected)
        plan={**chosen,'selected_action':sequences[selected][0],'candidates':[candidate(i) for i in order],
            'occupancy_probabilities':probability,'candidate_count':125,'particle_count':PARTICLES,'horizon':3,'imagined_transitions':PARTICLES*155,
            'environmental_prediction_calls':PARTICLES*HORIZON,'planning_ms':elapsed,'risk_coefficient':self.risk_coefficient,'sampling_seed':sample_seed,
            'predictor':'phase3b_empirical_age_hazard','fallback_occurred':False,'information':'Partial public history only; candidate-independent common random futures'}
        self.plans.append(plan);return ControllerAction(sequences[selected][0])
