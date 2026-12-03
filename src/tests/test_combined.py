"""Behavioral guards: no learning or held-out execution in this test module."""
from dataclasses import replace
import json
import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv
from src.domain import Scenario,Task,ScenarioRole
from src.rl.phase2.curriculum import CurriculumEnv,STAGES,stage1_pairs,geometry_key,make_scenario
from src.rl.phase2.evaluation import load_bank
from src.rl.phase2.protocol import ROOT,sha256,checkpoint_compatible
from src.rl.combined.reward import active_potential,bonus,MatchedReward
from src.rl.combined.control import Program,atomic,read,PER_SEED,CAPS,validate,check_preservation
from src.rl.combined.trainer import CampaignDiagnostics,BoundaryStop
from src.rl.combined.research import cycle_statistics

def scene(horizon=40,role=ScenarioRole.DEVELOPMENT):
    return Scenario('combined-test',(4,4),(0,0),(),(Task('t','i',(0,0),(0,2)),),horizon,7,role=role)

def test_reward_arithmetic_and_external_transition():
    a=MatchedReward(CurriculumEnv(1,fixed_scenario=scene()),shaping=True)
    b=CurriculumEnv(1,fixed_scenario=scene())
    obs,_=a.reset();b.reset();assert active_potential(obs)==-2
    next_obs,reward,term,trunc,info=a.step(3)
    raw=b.step(3)
    assert reward==pytest.approx(raw[1]+.101)
    assert info['external_reward']==raw[1]
    for key in obs:np.testing.assert_array_equal(next_obs[key],raw[0][key])
    last,r,term,trunc,info=a.step(3)
    assert term and not trunc and info['shaping_reward']==pytest.approx(.1)
    assert info['external_reward']==pytest.approx(9.9)

def test_timeout_is_absorbing_with_correct_terminal_observation():
    env=MatchedReward(CurriculumEnv(1,fixed_scenario=scene()),shaping=True)
    # Fixed curriculum budget is 24, independent of scenario's nominal horizon.
    vector=DummyVecEnv([lambda:env]);obs=vector.reset()
    env.unwrapped.set_execution_budget(1)
    obs,r,dones,infos=vector.step([4]);info=infos[0]
    assert dones[0] and info['original_truncated'] and not info['TimeLimit.truncated']
    assert info['shaping_reward']==pytest.approx(.2)
    assert info['external_reward']==pytest.approx(-.1)
    assert info['terminal_observation']['context'][5]>0
    assert obs['context'][0,5]==0 # reset observation must not enter shaping term
    assert env.previous['context'][5]==0
    vector.close()

def test_discounted_shaping_telescopes_and_original_variant():
    env=MatchedReward(CurriculumEnv(1,fixed_scenario=scene()),shaping=True)
    start,_=env.reset();total=0.
    for t,action in enumerate([4,3,4,3]):
        _,_,term,trunc,info=env.step(action);total+=.99**t*info['shaping_reward']
    assert term and total==pytest.approx(-.1*active_potential(start))
    original=MatchedReward(CurriculumEnv(1,fixed_scenario=scene()),shaping=False)
    original.reset();_,r,_,_,info=original.step(4)
    assert r==info['external_reward'] and info['shaping_reward']==0

def program(tmp_path):
    atomic(tmp_path/'EXECUTION_STATE.json',{})
    atomic(tmp_path/'EXPERIMENT_REGISTRY.json',{})
    atomic(tmp_path/'RESOURCE_BUDGET_LEDGER.json',{
        'runs':[],'maximum_new_collected':1647456,'actual_training_wall_seconds':0,
        'maximum_training_wall_seconds':86400})
    return Program(tmp_path)

def test_ledger_gates_duplicates_and_conservative_interruption(tmp_path):
    p=program(tmp_path)
    with pytest.raises(PermissionError):p.reserve('entropy',101,'hash','run')
    with pytest.raises(PermissionError):p.reserve('stage2',101,'hash','run')
    row=p.reserve('shaping',101,'hash','run')
    p.progress(row['run_id'],512,1.,'interrupted')
    with pytest.raises(PermissionError):p.reserve('shaping',202,'hash','run2')
    with pytest.raises(PermissionError):p.progress(row['run_id'],24580,1.)
    with pytest.raises(PermissionError):p.progress(row['run_id'],0,1.)
    assert read(tmp_path/'RESOURCE_BUDGET_LEDGER.json')['runs'][0]['reserved']==24576

def test_completed_runs_cannot_be_repeated_and_allocations_are_rollout_aligned(tmp_path):
    p=program(tmp_path);row=p.reserve('shaping',101,'hash','run')
    p.finish(row,{'actual_collected':24576,'training_wall_seconds':4.})
    with pytest.raises(PermissionError):p.reserve('shaping',101,'hash','run')
    for name,value in PER_SEED.items():assert value%512==0 and value*3<=CAPS[name]
    assert sum(CAPS.values())==1647456

def test_actual_manifest_seeds_roles_and_compatible_shapes():
    manifest=read(ROOT/'scenarios/phase2_v1/manifest.json')
    entries=[e for e in manifest['entries'] if e['stage']==2 and e['role']=='validation']
    bank=load_bank(ROOT/'scenarios/phase2_v1',2,'validation')
    assert [e['seed'] for e in entries]==[s.seed for s in bank]
    assert 2300035 not in [s.seed for s in bank] and 2300105 in [s.seed for s in bank]
    pairs=[pair for role in ('training','validation','debugging','final_id') for pair in stage1_pairs(role)]
    assert len(pairs)==len(set(pairs))==240
    one=CurriculumEnv(1);two=CurriculumEnv(2);three=CurriculumEnv(3)
    assert one.observation_space==two.observation_space
    assert one.observation_space!=three.observation_space
    manifest={'observation_contract':one.observation_contract(),'curriculum_stage':1}
    assert not checkpoint_compatible(manifest,two)
    with pytest.raises(PermissionError):load_bank(ROOT/'scenarios/phase2_v1',1,'final_id')
    with pytest.raises(PermissionError):CurriculumEnv(1,fixed_scenario=scene(role=ScenarioRole.FINAL_TEST)).reset()

def test_curriculum_layouts_and_cycle_measurement():
    train=make_scenario(3,'training',0);val=make_scenario(3,'validation',0)
    assert geometry_key(train)!=geometry_key(val)
    assert len({p[0] for p in train.static_obstacles})==1
    assert len({p[1] for p in val.static_obstacles})==1
    result=cycle_statistics([(0,0),(0,1)]*5)
    assert result['cycle_period']==2 and result['oscillation_fraction']==1
    assert cycle_statistics([(0,0)]*8)['cycle_period'] is None

def test_boundary_stop_persists_without_collection(tmp_path,monkeypatch):
    p=program(tmp_path);row=p.reserve('shaping',101,'hash','run')
    callback=CampaignDiagnostics(24576,p,row)
    callback.model=type('Model',(),{'num_timesteps':512})()
    monkeypatch.setattr('src.rl.combined.trainer.ROOT',tmp_path)
    (tmp_path/'runs/combined').mkdir(parents=True)
    (tmp_path/'runs/combined/STOP').touch()
    with pytest.raises(BoundaryStop):callback._on_rollout_start()
    assert read(tmp_path/'RESOURCE_BUDGET_LEDGER.json')['actual_new_collected']==512

def test_protected_inventory_matches():
    from src.rl.phase5.preservation import combined
    assert combined()>=2102 # README update authorized; original bytes remain in historical Git
