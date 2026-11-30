from dataclasses import replace
from collections import deque
import math
import numpy as np
import pytest
from src.domain import Task,DynamicEvent,ControllerMetadata
from src.env import ManufacturingEnv
from src.execution import RolloutRunner,select_controller,IncompatibleCheckpointError,ControllerUnavailableError
from src.recovery import RecoveryPolicy
from src.rl.rule_based import RuleBasedAgent
from src.utils.path_planning import astar_path,find_path,PathStatus


class Scripted:
    name='scripted'
    def __init__(self,actions): self.actions=iter(actions);self.resets=0
    def reset(self):self.resets+=1
    def act(self,obs):return next(self.actions,4)


def run_script(scenario,actions,*,retries=10,allow_fallback=False,limit=None,env=None):
    env=env or ManufacturingEnv(scenario=scenario)
    controller=Scripted(actions)
    metadata=ControllerMetadata('scripted','scripted',env.schema_version)
    return RolloutRunner(env,controller,metadata,RecoveryPolicy(retries,allow_fallback)).run(scenario=scenario,max_steps=limit)


def test_structured_path_outcomes():
    assert find_path(3,(0,0),(0,0),set(),set()).status==PathStatus.AT_GOAL
    assert find_path(3,(0,0),(0,2),set(),set()).nodes==((0,1),(0,2))
    assert find_path(3,(0,0),(0,2),{(1,0),(1,1),(1,2)},{(0,1)}).status==PathStatus.TEMPORARILY_BLOCKED
    assert find_path(3,(0,0),(2,2),{(0,1),(1,0)},set()).status==PathStatus.NO_ROUTE
    assert find_path(3,(0,0),(9,2),set(),set()).status==PathStatus.INVALID_SCENARIO


def test_astar_bfs_reference_expanded():
    rng=np.random.default_rng(429)
    for _ in range(150):
        shape=(5,7);start=(0,0);goal=(4,6)
        blocked={(x,y) for x in range(5) for y in range(7) if rng.random()<.25}-{start,goal}
        queue=deque([(start,0)]);seen={start};distance=None
        while queue:
            p,d=queue.popleft()
            if p==goal:distance=d;break
            for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                q=(p[0]+dx,p[1]+dy)
                if 0<=q[0]<5 and 0<=q[1]<7 and q not in seen and q not in blocked:
                    seen.add(q);queue.append((q,d+1))
        path=astar_path(shape,start,goal,blocked,{})
        assert (len(path) if path is not None else None)==distance


def test_already_at_pickup_and_overlapping_next_task(scenario):
    sc=replace(scenario,initial_robot=(0,1),tasks=(Task('a','A',(0,1),(0,2)),Task('b','B',(0,2),(2,2))))
    env=ManufacturingEnv(scenario=sc);env.reset();agent=RuleBasedAgent(env)
    assert agent.compute_action()==4 and agent.last_path_result.status==PathStatus.AT_GOAL
    result=agent.run_episode(scenario=sc)
    assert result['success'] and result['pickups']==2 and result['tasks_completed']==2


def test_dynamic_path_revalidation_uses_actual_state(scenario):
    sc=replace(scenario,grid_shape=(3,4),tasks=(Task('a','A',(0,3),(2,3)),),dynamic_events=(DynamicEvent(2,(0,2),4),),observation_mode='partial')
    env=ManufacturingEnv(scenario=sc);obs,_=env.reset();agent=RuleBasedAgent(env)
    assert agent.compute_action()==agent.compute_action()==3
    obs,*_=env.step(3);assert env.robot_pos==(0,1)
    assert agent.compute_action()==3
    obs,_,_,_,info=env.step(3);assert info['collision']
    next_action=agent.compute_action()
    assert next_action!=3 and env.robot_pos==(0,1)
    assert agent.current_path[0]!=(0,2)


def test_shared_controller_entry_points_identical(scenario):
    a=RuleBasedAgent(ManufacturingEnv(scenario=scenario)).run_episode(scenario=scenario)
    env=ManufacturingEnv(scenario=scenario);controller,meta=select_controller(env)
    b=RolloutRunner(env,controller,meta,RecoveryPolicy()).run(scenario=scenario).to_dict()
    assert a==b


def test_same_mission_recovery_preserves_progress_and_cost(scenario,monkeypatch):
    env=ManufacturingEnv(scenario=scenario);original=env.reset;calls=[]
    def reset(*args,**kwargs):calls.append(1);return original(*args,**kwargs)
    monkeypatch.setattr(env,'reset',reset)
    result=run_script(scenario,[3,0,3],env=env)
    assert result.success and result.steps==3 and result.collisions==1 and result.pickups==1
    assert result.reward==pytest.approx(5.7) and result.reward_components==pytest.approx(dict(time=-.3,collision=-5.,pickup=1.,delivery=10.))
    assert len(calls)==1 and len(result.recovery_decisions)==1
    assert result.trajectory[1].state_before.tasks[0].status=='picked'
    assert result.trajectory[1].state_after.tasks[0].status=='picked'
    assert {r.mission_id for r in result.trajectory}=={scenario.mission_id}
    assert {t.task_id for r in result.trajectory for t in r.state_after.tasks}=={'t1'}


def test_zero_retry_aborts_without_reset_or_unbound_variable(scenario):
    result=run_script(scenario,[0,3,3],retries=0)
    assert not result.success and result.steps==1 and result.collisions==1 and result.reward==-5.1
    assert result.termination_reason=='recovery_budget_exhausted:collision'
    assert result.recovery_decisions[0].attempt==0


def test_repeated_collisions_exhaust_bounded_recovery_with_all_costs(scenario):
    result=run_script(scenario,[0]*10,retries=2)
    assert result.steps==3 and result.collisions==3 and result.reward==pytest.approx(-15.3)
    assert [d.action for d in result.recovery_decisions]==['invalidate_path','invalidate_path','abort']
    assert result.termination_reason=='recovery_budget_exhausted:collision'


def test_temporary_wait_costs_are_included(scenario):
    sc=replace(scenario,static_obstacles=((1,0),(1,1),(1,2)),dynamic_events=(DynamicEvent(1,(0,1),3),))
    env=ManufacturingEnv(scenario=sc);controller,meta=select_controller(env)
    result=RolloutRunner(env,controller,meta,RecoveryPolicy(1)).run(scenario=sc)
    assert result.success and result.steps==5 and result.reward==pytest.approx(10.5)
    assert result.collisions==0 and result.recovery_decisions[0].action=='wait'
    assert len(result.recovery_decisions)==1


def test_explicit_mid_episode_fallback_is_reported(scenario):
    result=run_script(scenario,[0],allow_fallback=True)
    assert result.success and result.controller.requested_controller=='scripted'
    assert result.controller.effective_controller=='astar' and result.controller.fallback_occurred
    assert result.controller_changes==({'at_step':1,'from':'scripted','to':'astar','reason':'collision'},)
    assert result.trajectory[0].controller=='scripted' and result.trajectory[1].controller=='astar'


def test_runner_limit_and_invalid_action_reason(scenario):
    result=run_script(scenario,[4]*10,limit=3)
    assert result.truncated and result.termination_reason=='runner_budget' and result.steps==3
    assert result.trajectory[-1].truncated and result.reward==pytest.approx(-.3)
    assert result.final_state.execution_budget==3
    seen=[]
    class BudgetController(Scripted):
        def act(self,observation):
            seen.append(float(observation['context'][2]))
            return 4
    env=ManufacturingEnv(scenario=scenario)
    RolloutRunner(env,BudgetController([]),ControllerMetadata('scripted','scripted',env.schema_version)).run(scenario=scenario,max_steps=3)
    assert seen==pytest.approx([.3,.2,.1])
    bad=run_script(scenario,[9])
    assert bad.steps==0 and bad.termination_reason.startswith('controller_error:ValueError')


def test_incompatible_historical_checkpoint_rejected_before_load(scenario,monkeypatch,tmp_path):
    from pathlib import Path
    from stable_baselines3 import PPO
    env=ManufacturingEnv(scenario=scenario)
    def forbidden(*args,**kwargs):pytest.fail('Historical PPO must not be deserialized into v2')
    monkeypatch.setattr(PPO,'load',forbidden)
    # Synthetic file tests the exact no-manifest rejection without distributing weights.
    path=tmp_path/'unversioned_fixture.zip'
    path.write_bytes(b'Synthetic unversioned fixture; PPO.load must not run')
    with pytest.raises(IncompatibleCheckpointError,match='historical v1'):select_controller(env,'ppo',model_path=path)
    controller,meta=select_controller(env,'ppo',model_path=path,allow_fallback=True)
    assert controller.name=='astar' and meta.requested_controller=='ppo' and meta.effective_controller=='astar'
    assert meta.fallback_occurred and meta.fallback_reason and len(meta.checkpoint_identity)==64


def test_missing_model_and_invalid_controller_are_explicit(scenario,tmp_path):
    env=ManufacturingEnv(scenario=scenario)
    with pytest.raises(ControllerUnavailableError,match='missing'):select_controller(env,'ppo',model_path=tmp_path/'missing.zip')
    with pytest.raises(ValueError):select_controller(env,'DQN')
    _,meta=select_controller(env,'ppo',model_path=tmp_path/'missing.zip',allow_fallback=True)
    assert meta.fallback_occurred and 'missing' in meta.fallback_reason
    with pytest.raises(ValueError):RecoveryPolicy(-1)
