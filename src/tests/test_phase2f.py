"""Bounded research contract tests; the inherited suite prohibits PPO learning."""
import numpy as np
import pytest
from src.domain import Scenario,Task,DynamicEvent
from src.env import ManufacturingEnv
from src.rl.rule_based import RuleBasedAgent
from src.rl.phase2f.legal import legal_actions,DELTAS
from src.rl.phase2f.dagger import expert_action


@pytest.mark.parametrize('step',[0,1,2])
def test_public_mask_matches_actual_next_step_collision_semantics(step):
    scene=Scenario('mask',(6,6),(0,0),((1,0),),(Task('t','i',(0,1),(5,5)),),10,1,
        (DynamicEvent(1,(0,1),2),DynamicEvent(3,(0,0),2)))
    env=ManufacturingEnv(scenario=scene);obs,_=env.reset()
    for _ in range(step):obs,*_=env.step(4)
    base=env.snapshot();mask=legal_actions(obs)
    assert mask[4]
    for action in range(5):
        env.restore_state(scene,base);_,_,_,_,info=env.step(action)
        assert mask[action]==(not info['collision'])
    env.close()


def test_correction_uses_current_failed_state_without_rewinding_task_or_clock():
    scene=Scenario('correction',(6,6),(0,0),((1,0),),(Task('t','i',(0,1),(0,3)),),20,1)
    env=ManufacturingEnv(scenario=scene);obs,_=env.reset();expert=RuleBasedAgent()
    obs,*_=env.step(3);assert obs['context'][0]==1
    for _ in range(3):obs,*_=env.step(0) # invalid up, carrying state must survive
    before=env.snapshot();action=expert_action(expert,obs);nxt,*_=env.step(action)
    assert env.step_count==before.step_count+1 and nxt['context'][0]==1
    assert env.robot_pos==(0,2) and before.robot_pos==(0,1)


def test_unreachable_expert_state_is_rejected_without_fabricated_stay_label():
    scene=Scenario('unreachable',(6,6),(0,0),tuple((1,c) for c in range(5)),(Task('t','i',(3,3),(4,4)),),10,1,
        (DynamicEvent(1,(1,5),9),))
    env=ManufacturingEnv(scenario=scene);env.reset();obs,*_=env.step(4)
    with pytest.raises(RuntimeError,match='no correction label'):expert_action(RuleBasedAgent(),obs)


def test_snapshot_branches_preserve_task_events_rng_and_public_rules_match_oracle():
    import torch
    from src.rl.phase2f.world import branches
    from src.rl.phase2f.model import encode,baseline,EVENTS
    for dynamic in (False,True):
        scene=Scenario('branch'+str(dynamic),(6,6),(0,0),((1,1),),(Task('t','i',(0,1),(0,2)),),4,1,
            (DynamicEvent(1,(0,0),2),DynamicEvent(2,(0,2),1)) if dynamic else ())
        env=ManufacturingEnv(scenario=scene);obs,_=env.reset();agent=RuleBasedAgent()
        for _ in range(4):
            state=env.snapshot();values=branches(env,scene);assert env.snapshot()==state
            data={'grid':[],'context':[],'action':[]};expected=[]
            for v in values:
                grid,context=encode(v['observation']);data['grid'].append(grid);data['context'].append(context);data['action'].append(v['action'])
                info=v['info'];nxt=v['next_observation']
                expected.append([info['collision'],bool(info['reward_components']['pickup']),bool(info['reward_components']['delivery']),nxt['context'][0]>.5,nxt['context'][1]>.5,v['terminated'],v['truncated']])
            pred=baseline({k:np.asarray(v) for k,v in data.items()},True)
            np.testing.assert_array_equal(pred['events'],expected)
            np.testing.assert_allclose(pred['reward'],[v['reward'] for v in values],atol=1e-6)
            np.testing.assert_array_equal(pred['occupancy'],np.asarray([v['next_observation']['grid'][:,:,1].reshape(-1)>.5 for v in values]))
            chosen=values[int(agent.act(obs))];env.restore_state(scene,chosen['state']);obs=chosen['next_observation']
            if chosen['terminated'] or chosen['truncated']:break


def test_world_schema_action_agnostic_invariance_and_real_action_input():
    import torch
    from src.rl.phase2f.model import WorldModel,encode
    from src.rl.phase2f.world import make_scene
    env=ManufacturingEnv(scenario=make_scene(4,'train'));obs,_=env.reset();grid,context=encode(obs)
    g=torch.tensor(np.repeat(grid[None],5,0));x=torch.tensor(np.repeat(context[None],5,0));a=torch.arange(5)
    torch.manual_seed(101);aware=WorldModel(True);agnostic=WorldModel(False);agnostic.load_state_dict(aware.state_dict())
    assert sum(v.numel() for v in aware.parameters())<500000
    with torch.no_grad():out=aware(g,x,a);ignored=agnostic(g,x,a)
    assert out.shape==(5,49) and not torch.equal(out[0],out[1])
    assert all(torch.equal(ignored[0],ignored[i]) for i in range(1,5))
    assert len(context)==22


def test_partial_world_input_does_not_read_hidden_future_schedule_or_lifetimes():
    from src.rl.phase2f.model import encode
    from src.rl.phase2f.world import make_scene
    env=ManufacturingEnv(scenario=make_scene(9,'partial_evaluation'));obs,_=env.reset();grid,context=encode(obs)
    assert not grid[:,:,2].any() and not obs['schedule'].any() and context[6]==0
    assert not context[17:21].any()


def test_world_workspace_uses_saved_references_and_no_environment_steps(monkeypatch):
    from src.rl.phase2f.workspace import WorldWorkspace
    service=WorldWorkspace();entry=next(e for e in service.catalog() if e['kind']=='action_conditioned' and e['seed']==101)
    data=service.data('evaluation')
    def forbidden(*args,**kwargs):raise AssertionError('Workspace must not execute a simulator transition')
    monkeypatch.setattr(ManufacturingEnv,'step',forbidden)
    value=service.comparison(entry,data,0,4)
    assert value['new_simulator_transitions']==0 and value['candidate_action']==4 and not value['multistep_supported']
    assert value['checkpoint_sha256']==entry['sha256'] and value['reference'].startswith('Recorded')
    with pytest.raises(ValueError):service.comparison(entry,data,True,0)
    with pytest.raises(ValueError):service.comparison(entry,data,0,True)
    with pytest.raises(ValueError):service.data('train')


def test_world_renderer_distinguishes_prediction_from_recorded_execution():
    from src.dashboard.world_model import render_observation
    from src.rl.phase2f.world import make_scene
    env=ManufacturingEnv(scenario=make_scene(4,'train'));obs,_=env.reset()
    html=render_observation(obs['grid'],'PREDICTED - UNEXECUTED',position=(-1,0),predicted=True)
    assert 'Invalid predicted robot coordinates' in html and 'unexecuted prediction' in html
    actual=render_observation(obs['grid'],'RECORDED CANONICAL NEXT')
    assert 'recorded observation' in actual and 'PREDICTED' not in actual


def test_world_workspace_headless_navigation_prediction_and_partial_condition():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file('src/dashboard/dashboard.py').run(timeout=20)
    from src.tests.ui_navigation import navigate
    navigate(app,'World Model')
    assert not app.exception
    assert any('Prediction errors' in h.value for h in app.subheader)
    assert any('RECORDED CANONICAL NEXT' in m.value for m in app.markdown)
    assert any('PREDICTED NEXT - UNEXECUTED' in m.value for m in app.markdown)
    app.selectbox[1].set_value('Partial observation').run(timeout=20)
    assert not app.exception and any('Separate partial-observation' in w.value for w in app.warning)


def test_preservation_requests_filenames_and_rejects_unauthorized_historical_change(monkeypatch):
    from src.rl.phase2f import common as c
    from src.rl.phase2d import protocol as old
    from src.rl.phase5.preservation import protected
    monkeypatch.setattr(old,'preservation',protected) # only README is explicitly replaced in Phase5
    original=c.subprocess.check_output
    def named_diff(command,**kwargs):
        if command[:2]==['git','diff']:
            assert '--name-only' in command
            return b'src/env/manufacturing_env.py\n'
        return original(command,**kwargs)
    monkeypatch.setattr(c.subprocess,'check_output',named_diff)
    with pytest.raises(AssertionError,match='src/env/manufacturing_env.py'):c.preserve()
