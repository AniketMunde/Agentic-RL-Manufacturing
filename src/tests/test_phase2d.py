"""No-learning tests for Phase2D interventions, accounting and split integrity."""
from dataclasses import replace
import numpy as np
import pytest
import torch
from src.domain import Scenario,Task,ScenarioRole
from src.rl.phase2.curriculum import CurriculumEnv,make_scenario
from src.rl.phase2d.banks import load_family,symmetry_key
from src.rl.phase2d.features import relative_features,GoalRelativeExtractor,SpatialExtractor
from src.rl.phase2d.rewards import Phase2DReward,mission_potential,static_distance
from src.rl.phase2d.protocol import Journal,PER_SEED,passes,selection_key,REPORT,preservation
from src.rl.phase2d.trainer import make_vector,construct,inspect_initial,compare_reference,isolated_rng,TrainingDiagnostics
from src.rl.combined.control import read,atomic
from src.rl.phase2.protocol import ROOT

def settings():return read(ROOT/'reports/rehabilitation_phase2c/stage3_protocol_v1.json')['ppo']

def test_fresh_A_initial_state_matches_historical_weights_and_rng():
    vector=make_vector(3,101,settings(),'A')
    try:
        model=construct(vector,101,settings(),'A');inspect_initial(model,'A')
        run=next(r for r in read(ROOT/'reports/rehabilitation_phase2_combined/EXPERIMENT_REGISTRY.json')['runs'] if r['stage']==3 and r['training_seed']==101)
        before=torch.get_rng_state().clone();compare_reference(model,ROOT/run['directory']/'checkpoint_000000.zip')
        assert torch.equal(before,torch.get_rng_state()) and model.num_timesteps==0
    finally:vector.close()

def test_relative_geometry_occupancy_and_no_action_mask():
    scene=Scenario('features',(6,6),(0,0),((0,1),),(Task('t','i',(1,0),(5,5)),),60,seed=1)
    env=CurriculumEnv(3,fixed_scenario=scene);obs,_=env.reset()
    tensors={k:torch.tensor(v[None]) for k,v in obs.items()};features=relative_features(tensors)
    assert features.shape==(1,23)
    np.testing.assert_allclose(features[0,:7].numpy(),[0,0,.2,0,.2,0,.1])
    np.testing.assert_array_equal(features[0,16:20].numpy(),[0,1,0,0])
    assert env.action_space.n==5 # directions are features, not action filtering
    extractor=GoalRelativeExtractor(env.observation_space)
    assert extractor(tensors).shape==(1,568)

@pytest.mark.parametrize('architecture',['A','B','C','D'])
def test_models_fresh_round_trip_spaces_and_finite_probabilities(architecture,tmp_path):
    vector=make_vector(3,202,settings(),architecture)
    try:
        model=construct(vector,202,settings(),architecture);report=inspect_initial(model,architecture)
        obs=vector.reset();action,_=model.predict(obs,deterministic=True)
        assert action.shape==(4,) and np.isfinite(action).all() and model.num_timesteps==0
        path=tmp_path/'model.zip';model.save(path)
        from stable_baselines3 import PPO
        loaded=PPO.load(path,device='cpu');again,_=loaded.predict(obs,deterministic=True)
        np.testing.assert_array_equal(action,again)
        assert report['parameters']>0
        if architecture=='C':assert model.policy.features_dim==96
    finally:vector.close()

def test_static_potential_takes_gap_detour_and_telescopes_across_pickup():
    scene=Scenario('potential',(6,6),(0,0),tuple((1,c) for c in range(5)),
        (Task('t','i',(2,0),(2,1)),),60,7)
    env=Phase2DReward(CurriculumEnv(3,fixed_scenario=scene),True)
    obs,_=env.reset();assert mission_potential(obs)==-13
    total=0.;actions=[3]*5+[1]*2+[2]*5+[4,3]
    for t,a in enumerate(actions):
        _,r,term,trunc,info=env.step(a);total+=.99**t*info['shaping_reward']
        assert r==pytest.approx(info['external_reward']+info['shaping_reward'])
    assert term and total==pytest.approx(1.3)
    env.reset();env.unwrapped.set_execution_budget(1)
    _,_,term,trunc,info=env.step(4)
    assert term and not trunc and info['original_truncated'] and info['shaping_reward']==pytest.approx(1.3)
    with pytest.raises(ValueError):static_distance((2,2),((0,1),(1,0)),(0,0),(1,1))

def test_new_families_are_serialized_actual_seeds_and_protected_roles_rejected():
    manifest=read(ROOT/'scenarios/phase2d_v1/manifest.json')
    for family,count in [('id',100),('cross',100),('debug',16)]:
        bank=load_family(family);assert len(bank)==count
        assert [s.seed for s in bank]==[r['seed'] for r in manifest['entries'] if r['family']==family]
        assert all(s.role!=ScenarioRole.FINAL_TEST for s in bank)
    assert manifest['overlap_audit']['new_id_D4_training_overlap']==0
    assert len({symmetry_key(s) for s in load_family('id')})==100
    with pytest.raises(PermissionError):load_family('final_id')
    original=load_family('id')[0]
    rotated=replace(original,initial_robot=(original.initial_robot[1],5-original.initial_robot[0]),
        static_obstacles=tuple((c,5-r) for r,c in original.static_obstacles),
        tasks=tuple(replace(t,pickup=(t.pickup[1],5-t.pickup[0]),dropoff=(t.dropoff[1],5-t.dropoff[0])) for t in original.tasks))
    assert symmetry_key(original)==symmetry_key(rotated)

def test_joint_gate_cannot_hide_orientation_failure_or_collision_cost():
    good={'success_rate':.95,'completion_rate':.95,'mean_collisions':0.,'mean_steps_all':20.,
          'collision_rate_per_action':0.,'timeout_rate':.05,'fallback_count':0}
    evaluations={'id':{'aggregate':dict(good)},'cross':{'aggregate':dict(good)}}
    assert passes(evaluations)
    evaluations['cross']['aggregate']['success_rate']=.89;assert not passes(evaluations)
    assert selection_key(evaluations,4096)[0]==.89
    evaluations['cross']['aggregate']=dict(good,mean_collisions=.6);assert not passes(evaluations)

def test_no_stay_based_stop_and_exact_budget_progression(tmp_path):
    atomic(tmp_path/'EXECUTION_STATE.json',{})
    atomic(tmp_path/'EXPERIMENT_REGISTRY.json',{'runs':[],'decisions':{}})
    atomic(tmp_path/'RESOURCE_BUDGET_LEDGER.json',{'runs':[],'learning_wall_seconds':0})
    journal=Journal(tmp_path)
    with pytest.raises(PermissionError):journal.reserve('B',101,'hash','run')
    row=journal.reserve('A',101,'hash','run')
    callback=TrainingDiagnostics(99840,journal,row);callback.model=type('Model',(),{'num_timesteps':8192})()
    callback._on_rollout_start() # even an all-STAY policy is not an early-stop signal
    assert read(tmp_path/'RESOURCE_BUDGET_LEDGER.json')['actual_collected']==8192
    with pytest.raises(PermissionError):journal.progress(row['run_id'],99844,0.,0.,0)
    with pytest.raises(PermissionError):journal.reserve('A',101,'hash','duplicate')
    assert sum(3*v for v in PER_SEED.values())==2695680

def test_phase2d_preservation():
    from src.rl.phase5.preservation import protected
    assert protected()>=2663 # authorized README replacement retains the original Git object
