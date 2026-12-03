"""Focused imitation, transition, transfer and all-seed acceptance checks; no PPO learning."""
from copy import deepcopy
from dataclasses import replace
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from src.domain import ScenarioRole
from src.rl.phase2e import study as s
from src.rl.phase2e.results import all_seed_gate
from src.rl.phase2.curriculum import TrainingAdapter


def settings():return s.read(s.OLD/'PHASE2D_FROZEN_PROTOCOL.json')['ppo']


@pytest.mark.parametrize('index',[0,1,7,101,202,303,99999])
def test_expert_uses_actual_environment_all_phases_and_external_reward(index):
    scenario=s.make_scenario(3,'training',index);rows=s.expert_episode(scenario)
    assert len(rows)==s.optimal_static_steps(scenario,3) and rows[-1][4] and not rows[-1][5]
    assert sum(r[3] for r in rows)==pytest.approx(11-.1*len(rows))
    assert {r[6] for r in rows}=={0,1}
    assert all(set(r[0])==set(s.KEYS) and set(r[2])==set(s.KEYS) for r in rows)
    assert all(not np.any(r[0]['schedule']) for r in rows)
    assert all(np.array_equal(a[2][k],b[0][k]) for a,b in zip(rows,rows[1:]) for k in s.KEYS)


@pytest.mark.parametrize('role',[ScenarioRole.VALIDATION,ScenarioRole.FINAL_TEST,ScenarioRole.DEVELOPMENT])
def test_demonstrations_cannot_use_nontraining_roles(role):
    with pytest.raises(PermissionError):s.expert_episode(replace(s.make_scenario(3,'training',0),role=role))


def test_actor_training_transfer_and_serialization_preserve_logits_and_leave_critic_untrained(tmp_path):
    vector=s.make_vector(3,101,settings())
    try:
        model=s.build_model(vector,101,settings());scene=s.make_scenario(3,'training',0);examples=s.expert_episode(scene)
        obs={k:torch.tensor(np.stack([v[0][k] for v in examples])) for k in s.KEYS};actions=torch.tensor([v[1] for v in examples])
        critic={k:v.clone() for k,v in model.policy.state_dict().items() if not k.startswith(s.ACTOR_PREFIXES)}
        original={k:v.clone() for k,v in model.policy.state_dict().items() if k.startswith(s.ACTOR_PREFIXES)}
        opt=torch.optim.Adam(s.actor_parameters(model.policy),lr=.0003)
        opt.zero_grad();torch.nn.functional.cross_entropy(s.logits(model.policy,obs),actions).backward();opt.step()
        assert any(not torch.equal(model.policy.state_dict()[k],v) for k,v in original.items())
        assert all(torch.equal(model.policy.state_dict()[k],v) for k,v in critic.items())
        target=s.build_model(vector,303,settings());assert not target.policy.optimizer.state
        report=s.transfer_actor(model.policy,target.policy,obs)
        assert report['maximum_logit_difference']==0 and target.num_timesteps==0
        with torch.no_grad():before=s.logits(target.policy,obs)
        path=tmp_path/'imitation.zip';target.save(path);loaded=PPO.load(path,device='cpu')
        with torch.no_grad():assert torch.equal(before,s.logits(loaded.policy,obs))
        assert loaded.action_space.n==5 and loaded.policy.features_dim==545
    finally:vector.close()


def test_finite_timeout_has_original_external_reward_and_no_ppo_bootstrap():
    env=TrainingAdapter(s.CurriculumEnv(3,fixed_scenario=s.make_scenario(3,'training',0)))
    try:
        env.reset();env.unwrapped.set_execution_budget(1)
        _,reward,terminated,truncated,info=env.step(4)
        assert terminated and not truncated and info['original_truncated']
        assert info['external_reward']==reward==-.1 and info['shaping_reward']==0
    finally:env.close()


@pytest.mark.parametrize('bad',['seed','family','success','collision','action_rate','timeout','fallback'])
def test_acceptance_requires_all_seeds_both_families_and_original_costs(bad):
    metric={'success_rate':1.,'mean_collisions':0.,'collision_rate_per_action':0.,'timeout_rate':0.,'fallback_count':0}
    rows=[{'seed':seed,'models':{'behavior_cloning':{'families':{f:dict(metric) for f in ('id','cross')}}}} for seed in s.SEEDS]
    assert all_seed_gate(rows,'behavior_cloning');changed=deepcopy(rows)
    value=changed[-1]['models']['behavior_cloning']['families']['cross']
    if bad=='seed':changed[-1]['seed']=202
    elif bad=='family':changed[-1]['models']['behavior_cloning']['families'].pop('cross')
    else:
        key,new={'success':('success_rate',.89),'collision':('mean_collisions',.51),'action_rate':('collision_rate_per_action',.021),'timeout':('timeout_rate',.11),'fallback':('fallback_count',1)}[bad]
        value[key]=new
    assert not all_seed_gate(changed,'behavior_cloning')


def test_expert_split_filters_include_development_and_protected_definitions():
    keys=s.forbidden_geometries()
    assert all(s.symmetry_key(v) in keys for f in ('id','cross','debug') for v in s.load_family(f))
    assert s.PPO_CAP==24576 and s.PPO_CAP*len(s.SEEDS)==73728


def test_diagnostic_execution_keeps_method_identity_actual_actions_and_rng():
    vector=s.make_vector(3,101,settings())
    try:
        model=s.build_model(vector,101,settings())
        with torch.no_grad():
            model.policy.action_net.weight.zero_();model.policy.action_net.bias.zero_();model.policy.action_net.bias[4]=30
        before=torch.get_rng_state().clone();scene=s.make_scenario(3,'training',0)
        value=s.evaluate(model,[scene],'behavior_cloning','test-sha',stochastic=True)
        assert torch.equal(before,torch.get_rng_state())
        assert value['aggregate']['success_rate']==0 and value['aggregate']['fallback_count']==0
        trajectory=value['representative_trajectories'][0]['result']
        assert trajectory['controller']['effective_controller']=='behavior_cloning'
        assert trajectory['controller']['configuration']['deterministic'] is False
        assert all(r['controller']=='behavior_cloning' and r['action']==4 for r in trajectory['trajectory'])
    finally:vector.close()


def test_owned_lock_is_closed_before_cleanup_even_on_failure(monkeypatch,tmp_path):
    monkeypatch.setattr(s,'RAW',tmp_path)
    monkeypatch.setattr(s.torch,'set_num_interop_threads',lambda n:None)
    def fail():raise RuntimeError('controlled task interruption')
    monkeypatch.setattr(s,'data',fail)
    with pytest.raises(RuntimeError,match='controlled task interruption'):s.execute('data')
    assert not (tmp_path/'ACTIVE.lock').exists()
