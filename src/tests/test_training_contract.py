import numpy as np
import pytest
from src.rl.train import RewardTrackerCallback,build_training_model,main


def test_callback_all_slots_asynchronous_terminations():
    callback=RewardTrackerCallback()
    steps=[([1,10,100],[False,True,False]),([2,20,200],[True,False,False]),([3,30,300],[False,True,True])]
    for index,(rewards,dones) in enumerate(steps):
        callback.num_timesteps=(index+1)*3
        callback.locals={'rewards':np.array(rewards),'dones':np.array(dones),
            'infos':[{'tasks_completed':int(done),'success':bool(done),'termination_reason':'success' if done else 'running',
                      'collision':bool((index==0 and env==0) or (index==2 and env==2))} for env,done in enumerate(dones)]}
        assert callback._on_step()
    rows=callback.episode_statistics
    assert [(r['environment_index'],r['episode_return'],r['episode_length']) for r in rows]==[(1,10,1),(0,3,2),(1,50,2),(2,600,3)]
    assert [r['global_timestep'] for r in rows]==[3,6,9,9]
    assert rows[1]['collisions']==1 and rows[3]['collisions']==1
    assert all(r['tasks_completed']==1 and r['success'] and r['termination_reason']=='success' for r in rows)


def test_monitor_episode_statistics_and_bad_callback_shapes():
    callback=RewardTrackerCallback();callback.num_timesteps=10
    callback.locals={'rewards':np.array([.9]),'dones':np.array([True]),'infos':[{'episode':{'r':3.5,'l':4},'success':True,
        'tasks_completed':2,'termination_reason':'success'}]}
    callback._on_step();assert callback.episode_statistics[0]['episode_return']==3.5
    assert callback.episode_statistics[0]['episode_length']==4
    callback.locals={'rewards':np.array([1,2]),'dones':np.array([False])}
    with pytest.raises(ValueError):callback._on_step()


def test_untrained_ppo_v2_forward_contract_and_no_learning(config):
    model=build_training_model(config)
    try:
        obs=model.get_env().reset()
        actions,_=model.predict(obs,deterministic=True)
        assert actions.shape==(2,)
        next_obs,rewards,dones,infos=model.get_env().step(actions)
        assert next_obs['grid'].shape==(2,3,3,8) and next_obs['schedule'].shape==(2,10,4)
        assert model.num_timesteps==0 and rewards.shape==(2,) and dones.shape==(2,)
    finally:model.get_env().close()
    with pytest.raises(RuntimeError,match='disabled'):main()
