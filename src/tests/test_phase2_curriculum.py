from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv
from src.rl.phase2.curriculum import (STAGES, ROLES, CurriculumEnv, TrainingAdapter, make_scenario,
    stage1_pairs, seed_for, geometry_key, potential, shaping_term)
from src.rl.phase2.evaluation import TrivialController, evaluate_episode, load_bank, aggregate, wilson
from src.domain import ControllerAction


@pytest.mark.parametrize('stage',[1,2,3,4,5])
def test_curriculum_stage_configuration_and_observations(stage):
    env=CurriculumEnv(stage,stream_seed=5)
    obs,info=env.reset(seed=5)
    assert env.observation_space.contains(obs)
    assert tuple(obs['schedule'].shape)==(STAGES[stage].horizon,4)
    assert bool(obs['context'][0])==(stage==1)
    assert env.execution_budget==STAGES[stage].execution_budget
    assert env.scenario.role.value=='training'
    assert env.current_task_index==0 and len(env.tasks)==STAGES[stage].tasks
    assert all(t.status=='pending' for t in env.scenario.tasks)


def test_training_validation_separation_is_stronger_than_seed_only():
    assert set(stage1_pairs('training')).isdisjoint(stage1_pairs('validation'))
    assert len(stage1_pairs('validation'))==100
    roots=Path(__file__).resolve().parents[2]/'scenarios/phase2_v1'
    validation={geometry_key(s) for s in load_bank(roots,2,'validation')}
    assert not validation.intersection(geometry_key(make_scenario(2,'training',i)) for i in range(100))
    train=make_scenario(3,'training',2);val=make_scenario(3,'validation',2)
    assert len({r for r,c in train.static_obstacles})==1
    assert len({c for r,c in val.static_obstacles})==1
    namespaces={seed_for(stage,role,0) for stage in STAGES for role in ROLES}
    assert len(namespaces)==25


@pytest.mark.parametrize('role',['final_id','distribution_shift'])
def test_held_out_roles_cannot_be_executed(role):
    scenario=make_scenario(1,role,0)
    with pytest.raises(PermissionError):CurriculumEnv(1,fixed_scenario=scenario).reset()
    with pytest.raises(PermissionError):evaluate_episode(1,scenario,TrivialController('always_stay'),name='always_stay')
    with pytest.raises(PermissionError):load_bank('.',1,role)


def test_frozen_bank_counts_hashes_and_duplicate_content():
    from src.scenarios import load_scenario,scenario_fingerprint
    root=Path(__file__).resolve().parents[2]/'scenarios/phase2_v1'
    manifest=json.loads((root/'manifest.json').read_text())
    assert len(manifest['entries'])==820 and manifest['executed_final_scenarios']==0
    for stage in STAGES:
        rows=[r for r in manifest['entries'] if r['stage']==stage]
        assert len({r['geometry_key'] for r in rows})==164
        assert len([r for r in rows if r['role']=='validation'])==100
    for row in manifest['entries']:
        if row['role'] in {'final_id','distribution_shift'}:
            assert not (root/row['path']).exists(), 'Held-out contents must not be distributed'
            assert len(row['sha256'])==64 and len(row['geometry_key'])==64
            continue
        scenario=load_scenario(root/row['path'])
        assert scenario_fingerprint(scenario)==row['sha256']
        assert geometry_key(scenario)==row['geometry_key']


def test_random_policy_stream_is_not_rewound_by_recovery_reset():
    a=TrivialController('random',101);b=TrivialController('random',101)
    seq=[]
    for _ in range(100):
        seq.append(a.act(None));a.reset()
    assert seq==[b.act(None) for _ in range(100)]
    assert set(seq)==set(ControllerAction)


def test_reward_shaping_discounted_telescoping_and_terminal_boundary():
    env=CurriculumEnv(1,fixed_scenario=make_scenario(1,'debugging',0))
    before,_=env.reset()
    after,_,_,_,_=env.step(4)
    final,_,_,_,_=env.step(4)
    gamma=.99
    first=shaping_term(before,after,gamma)
    last=shaping_term(after,final,gamma,boundary=True)
    assert first+gamma*last==pytest.approx(-potential(before))
    assert shaping_term(before,after,gamma,boundary=True)==pytest.approx(-potential(before))
    assert potential(before)<0
    with pytest.raises(ValueError):shaping_term(before,after,1.)


def test_finite_budget_adapter_disables_time_limit_bootstrap_and_preserves_external_reward():
    scenario=make_scenario(1,'debugging',0)
    env=CurriculumEnv(1,fixed_scenario=scenario);env.reset()
    for _ in range(24):obs,r,terminated,truncated,info=env.step(4)
    assert truncated and not terminated and info['termination_reason']=='runner_budget'
    vector=DummyVecEnv([lambda:TrainingAdapter(CurriculumEnv(1,fixed_scenario=scenario))])
    vector.reset()
    for _ in range(24):obs,rewards,dones,infos=vector.step([4])
    assert dones[0] and infos[0]['original_truncated'] and not infos[0]['TimeLimit.truncated']
    assert 'terminal_observation' in infos[0]
    assert rewards[0]==pytest.approx(-.1)
    assert infos[0]['external_reward']==pytest.approx(-.1) and infos[0]['shaping_reward']==0
    vector.close()


def test_shaped_adapter_logs_reward_terms_without_changing_observation_contract():
    scenario=make_scenario(1,'debugging',0)
    shaped=TrainingAdapter(CurriculumEnv(1,fixed_scenario=scenario),'potential_manhattan_v1')
    before,_=shaped.reset();after,r,_,_,info=shaped.step(4)
    assert r==pytest.approx(info['external_reward']+shaping_term(before,after,.99))
    assert shaped.observation_space.contains(after)


def test_baseline_metrics_and_controller_provenance_are_behavioral():
    scenario=make_scenario(1,'debugging',0)
    row,result=evaluate_episode(1,scenario,TrivialController('greedy'),name='greedy')
    assert result.success and row['path_efficiency_success_only']==1
    assert row['collisions']==0 and not row['fallback_occurred']
    assert row['controller']==row['effective_controller']=='greedy'
    assert sum(row['action_counts'])==row['steps']
    summary=aggregate([row]);assert summary['success_rate']==1 and summary['completion_rate']==1
    assert 0<=wilson(1,1)[0]<=wilson(1,1)[1]<=1


def test_curriculum_validation_rejects_unknown_stage_and_seed_namespace_overflow():
    with pytest.raises(ValueError):CurriculumEnv(0)
    with pytest.raises(ValueError):seed_for(1,'training',100000)
    with pytest.raises(ValueError):TrainingAdapter(CurriculumEnv(1),'unknown')


def test_protocol_exact_validation_seed_ledger_and_explicit_untrained_stage_exception():
    root=Path(__file__).resolve().parents[2]
    protocol=json.loads((root/'reports/rehabilitation_phase2/protocol_v1.json').read_text())
    bank=json.loads((root/protocol['bank_manifest']).read_text())
    deviations=json.loads((root/'reports/rehabilitation_phase2/evidence/protocol_deviations.json').read_text())
    campaign=json.loads((root/'reports/rehabilitation_phase2/evidence/campaign_result.json').read_text())
    for stage in STAGES:
        actual=sorted(e['seed'] for e in bank['entries'] if e['stage']==stage and e['role']=='validation')
        declared=sorted(protocol['validation_seeds'][str(stage)])
        if stage==2:
            correction=next(d for d in deviations if d['id']=='D1')
            assert actual==correction['actual_frozen_bank_validation_seeds']
            assert declared==correction['original_declared_validation_seeds']
            assert not correction['training_affected'] and not campaign['stage2_attempted']
            assert actual!=declared
        else:
            assert actual==declared
