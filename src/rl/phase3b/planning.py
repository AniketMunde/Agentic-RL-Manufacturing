"""Bounded predictive planning over public reconstructed states; no simulator lookahead."""
from functools import lru_cache
import time
import numpy as np
from ...domain import ControllerAction,ControllerMetadata
from ...env import ManufacturingEnv
from ...execution import RolloutRunner
from ...recovery import RecoveryPolicy
from ...rl.rule_based import RuleBasedAgent
from ...utils.path_planning import astar_path
from ..phase2.evaluation import TrivialController
from . import common as c
from .state import PublicState,reconstruct
from .study import scene,model_for
from .evaluate import forecast

@lru_cache(maxsize=16384)
def distance(shape,static,a,b):
    path=astar_path(shape,a,b,set(static),set());return len(path) if path is not None else 1000

def remaining(state):
    robot=state.robot;cost=0
    for task in state.tasks[state.index:]:
        if task.status=='pending':cost+=distance(state.shape,tuple(sorted(state.static)),robot,task.pickup);robot=task.pickup
        cost+=distance(state.shape,tuple(sorted(state.static)),robot,task.dropoff);robot=task.dropoff
    return cost

class PredictivePlanner:
    def __init__(self,rates,model=None):
        self.rates,self.model=rates,model;self.history=[];self.plans=[];self.calls=0;self.neural_calls=0;self.latencies=[]
    def reset(self):pass # recovery never rewinds the mission or observed history
    def act(self,obs):
        start=time.perf_counter();state=PublicState.from_observation(obs);self.history.append(obs['grid'][:,:,1].copy());self.history=self.history[-4:]
        history=np.zeros((4,6,6),np.uint8);history[-len(self.history):]=self.history;valid=np.r_[np.zeros(4-len(self.history)),np.ones(len(self.history))]
        # Exogenous occupancy is action independent, so each depth shares one environmental forecast.
        dynamic=[];probe=state;h=history;v=valid
        for depth in range(3):
            if self.model:
                probe,_,h,v,_=forecast(probe,4,h,v,'learned',self.rates,self.model);self.neural_calls+=1
            else:probe,_=reconstruct(probe,4)
            dynamic.append(probe.dynamic)
        nodes=[(state,(),0.,[])];candidates=[]
        for depth in range(3):
            following=[]
            for current,sequence,reward,path in nodes:
                for action in range(5):
                    nxt,out=reconstruct(current,action,dynamic[depth]);self.calls+=1
                    following.append((nxt,sequence+(action,),reward+out['reward'],path+[nxt.robot]))
            nodes=following
        for final,sequence,reward,path in nodes:candidates.append((reward-.2*remaining(final),sequence,path))
        candidates.sort(key=lambda x:(-x[0],x[1]));best=candidates[0]
        latency=(time.perf_counter()-start)*1000;self.latencies.append(latency)
        self.plans.append({'sequence':list(best[1]),'selected_action':best[1][0],'predicted_path':[list(p) for p in best[2]],'score':best[0],
            'candidate_count':len(candidates),'mechanical_prediction_calls':155,'neural_prediction_calls':3 if self.model else 0,'planning_ms':latency,
            'top_candidates':[{'sequence':list(seq),'score':score} for score,seq,_ in candidates[:3]]})
        return ControllerAction(best[1][0])

def run():
    p=c.protocol();metrics=c.read(c.OUT/'metrics.json');rates=c.read(c.OUT/'frequency_baselines.json')
    if not metrics['reconstruction']['passed']:
        c.exclusive(c.OUT/'planning.json',{'status':'NOT EXECUTED','reason':'Reference reconstruction failed'});return
    methods=['astar','greedy','public_rule_mpc'];model=None
    if metrics['learned_mpc_permitted']:
        methods.append('hybrid_learned_mpc');model=model_for(c.read(c.OUT/'models.json')[0])
    results=[];examples=[]
    for method in methods:
        ticket=c.Ticket('planner_'+method,'evaluation',24*40);rows=[];total_calls=neural_calls=0;latencies=[]
        for j in range(24):
            from ...scenarios import scenario_fingerprint
            s=scene(60000+j,'planning');assert scenario_fingerprint(s)==p['frozen_banks']['planning'][j]['sha256'];env=ManufacturingEnv(scenario=s)
            agent=RuleBasedAgent() if method=='astar' else TrivialController('greedy',s.seed) if method=='greedy' else PredictivePlanner(rates,model if method=='hybrid_learned_mpc' else None)
            metadata=ControllerMetadata(method,method,env.schema_version,{'information':'partial public observations','fallback_allowed':False,'planner':'predicted states only; no simulator lookahead' if 'mpc' in method else 'classical reference'})
            started=time.perf_counter()
            try:result=RolloutRunner(env,agent,metadata,RecoveryPolicy(41),stall_limit=8).run(scenario=s,max_steps=40)
            finally:env.close()
            rows.append({'scenario_seed':s.seed,'success':result.success,'steps':result.steps,'collisions':result.collisions,'tasks_completed':result.tasks_completed,'reward':result.reward,'timeout':result.truncated,'wall_seconds':time.perf_counter()-started})
            if isinstance(agent,PredictivePlanner):
                total_calls+=agent.calls;neural_calls+=agent.neural_calls;latencies+=agent.latencies
                if j<2:examples.append({'controller':method,'scenario_seed':s.seed,'first_plans':agent.plans[:3],'actual_positions':[list(r.state_after.robot_pos) for r in result.trajectory[:3]]})
        item={'method':method,'missions':24,'success_rate':float(np.mean([r['success'] for r in rows])),'mean_collisions':float(np.mean([r['collisions'] for r in rows])),
            'mean_task_completion':float(np.mean([r['tasks_completed'] for r in rows])),'mean_external_reward':float(np.mean([r['reward'] for r in rows])),
            'mean_steps':float(np.mean([r['steps'] for r in rows])),'prediction_calls':total_calls,'neural_prediction_calls':neural_calls,'mean_planning_ms':float(np.mean(latencies)) if latencies else None,'episodes':rows}
        path=c.RAW/(method+'_planning.json');c.exclusive(path,item);ticket.finish(sum(r['steps'] for r in rows),path);results.append(item);c.emit(phase='planning',method=method,success=item['success_rate'])
    c.exclusive(c.RAW/'ui_planning.json',examples)
    c.exclusive(c.OUT/'planning.json',{'controllers':results,'learned_mpc':'EXECUTED' if model else 'NOT EXECUTED: learned environmental value and/or multi-step gate failed',
        'public_rule_mpc':'Separate classical reference explicitly authorized after reconstruction correctness; not learned MPC',
        'comparison':'All controllers use identical24 new partial-observation scenarios; A* receives no future schedules or lifetimes. No privileged oracle planner.'})
