"""Policy diagnostics over the canonical runner, without changing reference modules."""
from collections import Counter
from dataclasses import replace
import time
import numpy as np
import torch
from ...domain import ControllerAction,ControllerMetadata
from ...execution import RolloutRunner
from ...recovery import RecoveryPolicy
from ..phase2.curriculum import CurriculumEnv,STAGES
from ..phase2.evaluation import optimal_static_steps
from ..phase2.protocol import sha256


def inspect_policy(model,observation,include_features=True):
    with torch.no_grad():
        tensor,_=model.policy.obs_to_tensor(observation)
        features=model.policy.extract_features(tensor)
        latent=model.policy.mlp_extractor.forward_actor(features)
        logits=model.policy.action_net(latent)
        distribution=model.policy.get_distribution(tensor)
        probabilities=distribution.distribution.probs
        value=model.policy.predict_values(tensor)
        result={'logits':logits[0].cpu().tolist(),'action_probabilities':probabilities[0].cpu().tolist(),
            'deterministic_action':int(probabilities[0].argmax()),'entropy':float(distribution.entropy()[0]),
            'critic_value':float(value[0,0]),'action_ranking':probabilities[0].argsort(descending=True).cpu().tolist()}
        if include_features:result['features']=features[0].cpu().tolist()
        return result


class DiagnosticPPO:
    name='ppo'
    def __init__(self,model,deterministic=True,capture=False):
        self.model,self.deterministic,self.capture=model,deterministic,capture
        self.observations=[];self.policy_outputs=[];self.latencies=[]
    def reset(self):
        # Recovery reset must not rewind RNG or erase earlier records.
        pass
    def act(self,observation):
        if self.capture:
            self.observations.append({k:v.tolist() for k,v in observation.items()})
            self.policy_outputs.append(inspect_policy(self.model,observation))
        start=time.perf_counter()
        action,_=self.model.predict(observation,deterministic=self.deterministic)
        self.latencies.append(time.perf_counter()-start)
        return ControllerAction(int(np.asarray(action).item()))


def cycle_statistics(positions):
    positions=[tuple(p) for p in positions]
    reversals=sum(a==c and a!=b for a,b,c in zip(positions,positions[1:],positions[2:]))
    longest=0;period=None
    for size in range(2,7):
        for start in range(len(positions)):
            end=start+size
            while end<len(positions) and positions[end]==positions[end-size]:end+=1
            length=end-start-1
            if length>=2*size and len(set(positions[start:start+size]))>1 and length>longest:
                longest,period=length,size
    return {'immediate_reversals':reversals,'oscillation_fraction':reversals/max(1,len(positions)-2),
            'longest_periodic_movement_actions':longest,'cycle_period':period}


def run_policy(model,scenario,*,stage=1,deterministic=True,inference_seed=0,capture=False,checkpoint_hash=None):
    from ..phase2.curriculum import assert_development_role
    assert_development_role(scenario)
    env=CurriculumEnv(stage,fixed_scenario=scenario)
    controller=DiagnosticPPO(model,deterministic,capture)
    metadata=ControllerMetadata('ppo','ppo',env.schema_version,{'deterministic':deterministic,
        'inference_mode':'deterministic' if deterministic else 'stochastic_diagnostic',
        'inference_rng_seed':inference_seed,'fallback_allowed':False,'curriculum_stage':stage},checkpoint_hash)
    wall_start=time.perf_counter()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(inference_seed)
        try:
            result=RolloutRunner(env,controller,metadata,RecoveryPolicy(STAGES[stage].execution_budget+1),
                stall_limit=8).run(scenario=scenario,max_steps=STAGES[stage].execution_budget)
        finally:env.close()
    positions=[scenario.initial_robot]+[r.state_after.robot_pos for r in result.trajectory]
    counts=Counter(int(r.action) for r in result.trajectory)
    progress=0
    for r in result.trajectory:
        task=r.state_before.tasks[r.state_before.current_task_index]
        goal=task.dropoff if task.status=='picked' else task.pickup
        distance=lambda p:sum(abs(a-b) for a,b in zip(p,goal))
        progress+=distance(r.state_before.robot_pos)-distance(r.state_after.robot_pos)
    summary={'stage':stage,'scenario_id':scenario.scenario_id,'scenario_seed':scenario.seed,
        'controller':'ppo','effective_controller':'ppo','fallback_occurred':False,'success':result.success,
        'completion':result.tasks_completed/result.total_tasks,'deliveries':result.tasks_completed,'pickups':result.pickups,
        'steps':result.steps,'reward_v1':result.reward,'collisions':result.collisions,
        'timeout':result.truncated,'termination_reason':result.termination_reason,
        'action_counts':[counts[i] for i in range(5)],'stay_fraction':counts[4]/result.steps,
        'goal_distance_progress':progress,'recovery_events':len(result.recovery_decisions),
        'path_efficiency_success_only':optimal_static_steps(scenario,stage)/result.steps if result.success else None,
        'mean_inference_ms':1000*float(np.mean(controller.latencies)),**cycle_statistics(positions),
        'episode_wall_seconds':time.perf_counter()-wall_start,
        'deterministic':deterministic,'inference_seed':inference_seed}
    return summary,result,controller
