import json
from pathlib import Path
import numpy as np
import pytest
import torch
from src.rl.phase2.protocol import BudgetLedger, AUTHORIZATION, sha256, validate_protocol, checkpoint_compatible
from src.rl.phase2.pilot import Diagnostics, JsonLogger, inspect_model, build_model, make_vector, selection_key, memory_bytes
from src.rl.phase2.curriculum import CurriculumEnv, make_scenario
from src.env import ManufacturingEnv
from src.execution import select_controller, IncompatibleCheckpointError


def settings():
    return dict(n_envs=4,n_steps=128,batch_size=64,n_epochs=10,learning_rate=.0003,gamma=.99,
        gae_lambda=.95,ent_coef=0.,clip_range=.2,vf_coef=.5,max_grad_norm=.5,target_kl=.03)


def test_budget_reservation_counts_crashed_runs_and_prevents_overshoot_and_duplicates(tmp_path):
    ledger=BudgetLedger(tmp_path,'hash',maximum=24576)
    run=ledger.reserve(stage=1,seed=101,transitions=24576)
    with pytest.raises(PermissionError):ledger.reserve(stage=1,seed=202,transitions=512)
    with pytest.raises(PermissionError):ledger.reserve(stage=1,seed=101,transitions=512)
    with pytest.raises(PermissionError):ledger.finish(run,24580)
    ledger.finish(run,8192)
    assert ledger.read()['runs'][0]['actual_collected']==8192
    with pytest.raises(PermissionError):ledger.finish(run,0)
    with pytest.raises(PermissionError):BudgetLedger(tmp_path,'different',maximum=24576)


@pytest.mark.parametrize('kwargs',[
    {'stage':3,'seed':101,'transitions':512}, {'stage':1,'seed':999,'transitions':512},
    {'stage':1,'seed':101,'transitions':25000}, {'stage':1,'seed':101,'transitions':25088},
    {'stage':2,'seed':101,'transitions':40960}])
def test_unauthorized_stage_seed_budget_or_progression_rejected(tmp_path,kwargs):
    with pytest.raises(PermissionError):BudgetLedger(tmp_path,'hash').reserve(**kwargs)


def test_stage2_reservation_requires_explicit_passed_parent(tmp_path):
    ledger=BudgetLedger(tmp_path,'hash')
    ledger.reserve(stage=2,seed=101,transitions=40960,stage1_passed=True)
    assert ledger.read()['runs'][0]['reserved']==40960


def test_authorization_and_frozen_hash_checked_before_training(tmp_path):
    from src.rl.train import main
    with pytest.raises(RuntimeError,match='disabled'):main()
    with pytest.raises(PermissionError,match='authorization'):main(str(tmp_path/'missing'),phase2_authorization='bad',protocol_sha256='x')
    path=tmp_path/'protocol.json';path.write_text('{}')
    with pytest.raises(PermissionError,match='SHA-256'):validate_protocol(path,'bad',AUTHORIZATION)


def test_untrained_policy_preprocessing_gradients_and_checkpoint_scope(tmp_path):
    vector=make_vector(1,101,settings())
    try:
        model=build_model(vector,101,settings())
        report=inspect_model(model)
        assert report['parameters']==47878 and report['feature_dimensions']==305
        assert report['feature_batch_shape']==[4,305] and report['finite_values']
        assert set(report['extractors'].values())=={'Flatten'}
        assert model.num_timesteps==0
        probs=np.array(report['initial_action_probabilities'])
        assert probs.shape==(4,5) and np.allclose(probs.sum(axis=1),1)
        path=tmp_path/'checkpoint.zip';model.save(path)
        env=CurriculumEnv(1,fixed_scenario=make_scenario(1,'debugging',0))
        manifest={'sha256':sha256(path),'observation_contract':json.loads(json.dumps(env.observation_contract())),
                  'curriculum_stage':1,'environment_version':'manufacturing_v2_curriculum_finite_v1'}
        path.with_suffix('.manifest.json').write_text(json.dumps(manifest))
        assert checkpoint_compatible(manifest,env)
        agent,metadata=select_controller(env,'ppo',model_path=path)
        assert metadata.effective_controller=='ppo' and not metadata.fallback_occurred
        with pytest.raises(IncompatibleCheckpointError,match='curriculum'):
            select_controller(ManufacturingEnv(scenario=env.fixed),'ppo',model_path=path)
        with pytest.raises(IncompatibleCheckpointError,match='curriculum'):
            select_controller(CurriculumEnv(2),'ppo',model_path=path)
        manifest['sha256']='wrong';path.with_suffix('.manifest.json').write_text(json.dumps(manifest))
        with pytest.raises(IncompatibleCheckpointError,match='hash'):
            select_controller(env,'ppo',model_path=path)
    finally:vector.close()


def test_learning_diagnostics_all_vector_slots_and_transition_cap():
    import time
    callback=Diagnostics(512,time.perf_counter(),600,2_000_000_000)
    callback.num_timesteps=4
    callback.locals={'rewards':np.array([1.,2.,3.,4.]),'dones':np.array([True,False,True,False]),
        'actions':np.array([0,1,3,4]),'new_obs':{'x':np.array([0.])},'log_probs':torch.tensor([-1.,-1.,-1.,-1.]),
        'infos':[{'goal_distance_progress':1,'collision':False,'pickup_event':False,'success':i%2==0,
                  'tasks_completed':int(i%2==0),'termination_reason':'success' if i%2==0 else 'running'} for i in range(4)]}
    assert callback._on_step()
    assert callback.actions.tolist()==[1,1,0,1,1] and callback.progress==4
    assert [r['environment_index'] for r in callback.episode_statistics]==[0,2]
    callback.num_timesteps=516
    with pytest.raises(RuntimeError,match='cap'):callback._on_step()


def test_undefined_explained_variance_is_reported_but_nonfinite_loss_rejected(tmp_path):
    logger=JsonLogger(tmp_path/'metrics.jsonl')
    logger.write({'train/explained_variance':float('nan'),'train/value_loss':1.},{},step=512)
    data=json.loads((tmp_path/'metrics.jsonl').read_text())
    assert data['train/explained_variance'] is None and data['undefined_metrics']
    with pytest.raises(FloatingPointError):logger.write({'train/value_loss':float('nan')},{},step=1024)


def test_checkpoint_selection_uses_validation_and_earlier_tie_break():
    payload={'aggregate':{'success_rate':.9,'completion_rate':.9,'mean_collisions':0.,'mean_steps_all':8.}}
    assert selection_key(payload,4096)>selection_key(payload,8192)
    assert memory_bytes()>0
