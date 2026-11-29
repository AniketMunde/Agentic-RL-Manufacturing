from dataclasses import replace
from copy import deepcopy
import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env
from src.domain import Task,DynamicEvent,EnvironmentState
from src.env import ManufacturingEnv


def equal_obs(a,b):return all(np.array_equal(a[k],b[k]) for k in a)


def test_seeded_reset_and_generator_progression():
    env=ManufacturingEnv(grid_size=5,num_obstacles=2,num_tasks=2,dynamic_block_prob=.5)
    a,ia=env.reset(seed=42);scene=env.scenario
    b,ib=env.reset(seed=42)
    assert equal_obs(a,b) and scene==env.scenario and ia==ib
    env.reset();assert env.scenario!=scene


def test_explicit_injection_goal_and_reward_events(scenario):
    env=ManufacturingEnv(scenario=scenario);obs,info=env.reset(options={'scenario':scenario.to_dict()})
    assert env.tasks[0].task_id=='t1' and env.robot_pos==(0,0)
    assert obs['grid'][0,1,6]==1 and obs['grid'][0,2,5]==1 and obs['context'][0]==0
    _,r,t,tr,i=env.step(0)
    assert r==-5.1 and i['collision'] and i['reward_components']==dict(time=-.1,collision=-5.,pickup=0.,delivery=0.)
    obs,r,t,tr,i=env.step(3)
    assert r==.9 and env.tasks[0].status=='picked' and obs['grid'][0,2,6]==1 and obs['context'][0]==1
    _,r,t,tr,i=env.step(3)
    assert r==9.9 and t and not tr and i['termination_reason']=='success' and env.current_task_index==1
    with pytest.raises(RuntimeError):env.step(4)


def test_observation_eliminates_active_task_alias(scenario):
    a=replace(scenario,tasks=(Task('a','A',(0,1),(2,2),3),Task('b','B',(1,0),(2,1),1)))
    b=replace(a,tasks=tuple(reversed(deepcopy(a.tasks))))
    ea,eb=ManufacturingEnv(scenario=a),ManufacturingEnv(scenario=b)
    oa,_=ea.reset();ob,_=eb.reset()
    assert not equal_obs(oa,ob)
    assert oa['grid'][0,1,6]==1 and ob['grid'][1,0,6]==1
    assert not np.array_equal(oa['tasks'],ob['tasks'])


def test_dynamic_expiry_exact_schedule_and_reward(scenario):
    sc=replace(scenario,dynamic_events=(DynamicEvent(1,(0,1),2),))
    env=ManufacturingEnv(scenario=sc);obs,_=env.reset()
    assert obs['schedule'][0,0]==1
    obs,r,_,_,i=env.step(3)
    assert i['collision'] and r==-5.1 and obs['grid'][0,1,2]==pytest.approx(.1)
    _,r,_,_,i=env.step(3);assert i['collision'] and r==-5.1
    obs,r,_,_,i=env.step(3);assert not i['collision'] and r==.9 and not env.dynamic_blocks


def test_full_timer_and_future_observable_partial_intentional(scenario):
    def obs(lifetime,mode):
        sc=replace(scenario,observation_mode=mode,dynamic_events=(DynamicEvent(1,(1,1),lifetime),))
        env=ManufacturingEnv(scenario=sc);env.reset();return env.step(4)[0]
    assert not equal_obs(obs(2,'full'),obs(4,'full'))
    assert equal_obs(obs(2,'partial'),obs(4,'partial'))


def test_remaining_time_is_observed_and_truncation(scenario):
    env=ManufacturingEnv(scenario=replace(scenario,max_steps=2));first,_=env.reset()
    later,*_=env.step(4)
    assert first['context'][2]==1 and later['context'][2]==.5
    _,r,t,tr,info=env.step(4)
    assert tr and not t and info['termination_reason']=='environment_budget'


def test_scheduled_birth_under_robot_has_policy_independent_occupancy(scenario):
    sc=replace(scenario,dynamic_events=(DynamicEvent(1,(0,0),3),))
    a,b=ManufacturingEnv(scenario=sc),ManufacturingEnv(scenario=sc);a.reset();b.reset()
    assert not a.step(4)[-1]['collision']
    b.step(1)
    assert a.dynamic_blocks==b.dynamic_blocks=={(0,0):3}
    assert a.robot_pos!=(b.robot_pos)


def test_state_restore_matches_continuation(scenario):
    sc=replace(scenario,dynamic_events=(DynamicEvent(1,(1,1),3),))
    a=ManufacturingEnv(scenario=sc);a.reset();a.step(3);state=a.snapshot()
    b=ManufacturingEnv(scenario=sc);b.restore_state(sc,EnvironmentState.from_dict(state.to_dict()))
    for action in [4,3]:
        ao,*ar=a.step(action);bo,*br=b.step(action)
        assert equal_obs(ao,bo) and ar==br and a.snapshot()==b.snapshot()
    with pytest.raises(ValueError):b.restore_state(replace(sc,scenario_id='other'),state)
    with pytest.raises(ValueError):b.restore_state(replace(sc,dynamic_events=()),state)


@pytest.mark.parametrize('action',[True,-1,5,1.5,'right',np.array([3])])
def test_invalid_actions_explicit(scenario,action):
    env=ManufacturingEnv(scenario=scenario);env.reset()
    with pytest.raises(ValueError):env.step(action)


def test_reset_cannot_change_observation_contract(scenario):
    env=ManufacturingEnv(scenario=scenario)
    with pytest.raises(ValueError):env.reset(options={'scenario':replace(scenario,max_steps=12)})
    with pytest.raises(ValueError):env.reset(seed=999)


def test_gymnasium_sb3_checker_and_bounds():
    env=ManufacturingEnv(grid_size=4,num_obstacles=1,num_tasks=2,max_steps=10)
    check_env(env,warn=True)
    obs,_=env.reset(seed=10)
    assert env.observation_space.contains(obs)
