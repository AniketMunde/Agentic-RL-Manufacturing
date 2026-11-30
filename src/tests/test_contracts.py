from copy import deepcopy
from dataclasses import replace
import json
import pytest
from src.domain import Task,TaskPlan,Scenario,DynamicEvent,ControllerMetadata,ControllerAction,ScenarioRole
from src.scenarios import LocationRegistry,generate_scenario,load_scenario,save_scenario,scenario_fingerprint


@pytest.mark.parametrize('kwargs',[
    {'task_id':''},{'item':''},{'pickup':[-1,0]},{'pickup':[True,0]},
    {'dropoff':[0,1]},{'priority':0},{'priority':4},{'status':'lost'}])
def test_invalid_task_rejected(kwargs):
    args=dict(task_id='t',item='A',pickup=(0,1),dropoff=(0,2));args.update(kwargs)
    with pytest.raises(ValueError): Task(**args)


@pytest.mark.parametrize('changes',[
    {'grid_shape':(1,3)},{'initial_robot':(3,0)},{'max_steps':0},{'seed':-1},
    {'static_obstacles':((0,1),)},{'static_obstacles':((1,1),(1,1))},
    {'tasks':()},{'observation_mode':'unknown'},{'role':'invalid'},
    {'dynamic_events':(DynamicEvent(11,(1,1),2),)},
    {'dynamic_events':(DynamicEvent(1,(3,1),2),)},
    {'dynamic_events':(DynamicEvent(1,(1,1),2),DynamicEvent(1,(1,2),2))}])
def test_scenario_invariants(scenario,changes):
    with pytest.raises(ValueError): replace(scenario,**changes)


def test_unreachable_scenario_rejected():
    with pytest.raises(ValueError,match='unreachable'):
        Scenario('bad',(3,3),(0,0),((0,1),(1,0)),(Task('t','A',(2,1),(2,2)),),10)


def test_plan_duplicate_ids_and_nonpending_rejected(scenario):
    with pytest.raises(ValueError): TaskPlan('p','command',(scenario.tasks[0],scenario.tasks[0]))
    task=deepcopy(scenario.tasks[0]);task.status='picked'
    with pytest.raises(ValueError):TaskPlan('p','command',(task,))


def test_location_registry_explicit_errors():
    with pytest.raises(ValueError):LocationRegistry({'Storage A':(0,1),' storage  a ':(0,2)})
    registry=LocationRegistry({'Storage A':(0,1)})
    assert registry.resolve('  STORAGE  a ')==(0,1)
    with pytest.raises(ValueError,match='Unknown'):registry.resolve('unknown')


def test_scenario_serialization_replay_and_no_overwrite(scenario,tmp_path):
    path=tmp_path/'scenario.json';save_scenario(scenario,path)
    assert load_scenario(path)==scenario
    assert scenario_fingerprint(load_scenario(path))==scenario_fingerprint(scenario)
    with pytest.raises(FileExistsError):save_scenario(scenario,path)


def test_generation_is_bounded_and_deterministic():
    a=generate_scenario(seed=12);b=generate_scenario(seed=12)
    assert a==b and a.dynamic_events==b.dynamic_events
    for kwargs in [dict(grid_shape=(2,2),num_obstacles=3),dict(dynamic_block_prob=float('nan')),dict(num_tasks=0)]:
        with pytest.raises(ValueError):generate_scenario(**kwargs)


def test_controller_substitution_requires_provenance():
    with pytest.raises(ValueError):ControllerMetadata('ppo','astar','v2')
    with pytest.raises(ValueError):ControllerMetadata('ppo','astar','v2',fallback_occurred=True)
    assert ControllerAction(4).name=='STAY'
    with pytest.raises(ValueError):ControllerAction(5)
