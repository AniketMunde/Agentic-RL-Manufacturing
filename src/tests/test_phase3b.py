"""Shared mechanics, public reconstruction, uncertainty and no-oracle planning."""
from dataclasses import replace
import subprocess,types
import numpy as np
import pytest
import torch
from src.domain import Scenario,Task,DynamicEvent
from src.env import ManufacturingEnv
from src.rl.rule_based import RuleBasedAgent
from src.rl.phase3b.state import PublicState,reconstruct
from src.rl.phase3b.study import EventModel,ages
from src.rl.phase3b.evaluate import occupancy_sample

@pytest.mark.parametrize('mode',['full','partial'])
def test_shared_refactor_and_public_reconstruction_match_historical_canonical_transitions(mode):
    code=subprocess.check_output(['git','show','66dce57:src/env/manufacturing_env.py']).decode()
    module=types.ModuleType('src.env._phase3a_reference');module.__package__='src.env';exec(compile(code,'historical_env.py','exec'),module.__dict__)
    scene=Scenario('reconstruction',(6,6),(0,0),((1,1),),(Task('t0','i0',(0,1),(0,2)),Task('t1','i1',(2,1),(2,2))),20,4,
        (DynamicEvent(1,(0,0),2),DynamicEvent(2,(0,2),2),DynamicEvent(5,(2,1),3)),mode)
    env=ManufacturingEnv(scenario=scene);old=module.ManufacturingEnv(scenario=scene);obs,_=env.reset();old.reset();agent=RuleBasedAgent()
    for step in range(20):
        base=env.snapshot();old_base=old.snapshot();state=PublicState.from_observation(obs)
        for action in range(5):
            env.restore_state(scene,base);old.restore_state(scene,old_base)
            nxt,r,t,tr,info=env.step(action);previous=old.step(action)
            assert (r,t,tr)==previous[1:4] and info==previous[4]
            assert all(np.array_equal(nxt[k],previous[0][k]) for k in nxt)
            occupied=frozenset(map(tuple,np.argwhere(nxt['grid'][:,:,1]>.5)))
            predicted,out=reconstruct(state,action,None if mode=='full' else occupied)
            assert out['reward']==r and out['terminated']==t and out['timeout']==tr
            assert all(np.array_equal(predicted.observation()[k],nxt[k]) for k in nxt)
        env.restore_state(scene,base);old.restore_state(scene,old_base);action=int(agent.act(obs));obs,_,t,tr,_=env.step(action);old.step(action)
        if t or tr:
            final=PublicState.from_observation(obs);again,out=reconstruct(final,4)
            assert again==final and out['reward']==0;break

def test_partial_identical_inputs_can_have_different_unobservable_births():
    base=Scenario('unknown',(6,6),(0,0),(),(Task('t','i',(0,1),(0,2)),),10,1,(), 'partial')
    a=ManufacturingEnv(scenario=replace(base,dynamic_events=(DynamicEvent(1,(1,1),2),)))
    b=ManufacturingEnv(scenario=replace(base,dynamic_events=(DynamicEvent(1,(2,2),4),)))
    x,_=a.reset();y,_=b.reset();assert all(np.array_equal(x[k],y[k]) for k in x)
    assert PublicState.from_observation(x)==PublicState.from_observation(y)
    nx,*_=a.step(4);ny,*_=b.step(4);assert not np.array_equal(nx['grid'][:,:,1],ny['grid'][:,:,1])

def test_temporal_exogenous_network_small_and_history_age_observable():
    model=EventModel();history=torch.zeros(2,4,6,6);history[0,-2:,0,0]=1;valid=torch.ones(2,4);static=torch.zeros(2,6,6)
    output=model(history,valid,static);assert output.shape==(2,36,2) and sum(v.numel() for v in model.parameters())<150000
    assert ages(history.numpy(),valid.numpy())[0,0,0]==1
    output.sum().backward();assert all(torch.isfinite(v.grad).all() for v in model.parameters())

def test_probability_sampling_respects_static_cells_and_one_visible_birth():
    current=np.zeros((6,6),bool);current[0,0]=1;static=np.zeros_like(current);static[1,1]=1;prob=np.ones((6,6,2))*.9;rng=np.random.default_rng(42)
    for _ in range(100):
        nxt=occupancy_sample(current,prob,static,rng);assert not nxt[1,1] and np.sum(nxt&~current)<=1

def test_public_mpc_never_calls_environment_lookahead(monkeypatch):
    from src.rl.phase3b.planning import PredictivePlanner
    scene=Scenario('mpc',(6,6),(0,0),(),(Task('t','i',(0,1),(0,2)),),10,1,(), 'partial');env=ManufacturingEnv(scenario=scene);obs,_=env.reset()
    def forbidden(*args,**kwargs):raise AssertionError('No simulator lookahead')
    monkeypatch.setattr(ManufacturingEnv,'step',forbidden)
    planner=PredictivePlanner({'birth':.002,'removal':.3,'age_removal':[0,.3,.5,1]});action=planner.act(obs)
    assert int(action)==3 and planner.calls==155 and planner.plans[0]['candidate_count']==125

def test_evaluation_budget_rejects_reservation_over_cap(monkeypatch,tmp_path):
    from src.rl.phase3b import common as c
    monkeypatch.setattr(c,'OUT',tmp_path);c.exclusive(tmp_path/'budget.json',{'tasks':[]})
    with pytest.raises(AssertionError):c.Ticket('unauthorized','evaluation',30001)


def test_open_loop_feedback_never_reads_future_reference_states_or_simulator(monkeypatch):
    from src.rl.phase3b.workspace import predict_case
    s=Scenario('no-oracle',(6,6),(0,0),(),(Task('t','i',(0,1),(0,2)),),20,1,(), 'partial');env=ManufacturingEnv(scenario=s);obs,_=env.reset()
    case={'initial':PublicState.from_observation(obs),'history':np.zeros((4,6,6),np.uint8),'valid':np.array([0,0,0,1]),'actions':[3,3,4,0,1,4,4,3,2,4],
        'states':['unreadable future'],'reference_grids':['unreadable future']}
    def forbidden(*args,**kwargs):raise AssertionError('No simulator correction allowed')
    monkeypatch.setattr(ManufacturingEnv,'step',forbidden)
    rates={'birth':.002,'removal':.3,'age_removal':[0,.3,.5,1]};first=predict_case(case,'age_hazard',rates,horizon=10)
    case['states']=[None]*10;case['reference_grids']=np.ones((10,6,6,8))*999
    second=predict_case(case,'age_hazard',rates,horizon=10)
    assert first['new_simulator_transitions']==0 and all(np.array_equal(a,b) for a,b in zip(first['predicted_grids'],second['predicted_grids']))
    assert len(first['predicted_grids'])==10 and first['predicted_contexts'][-1][1]==1 # completed task remains absorbed


def test_structured_workspace_headless_horizons_and_explicit_known_learned_labels():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file('src/dashboard/dashboard.py').run(timeout=20)
    from src.tests.ui_navigation import navigate
    navigate(app,'World Model')
    choice=next(r for r in app.radio if r.label=='Prediction contract');choice.set_value('Structured temporal').run(timeout=20)
    assert not app.exception
    assert any('Known: movement' in text.value and 'Learned:' in text.value for text in app.caption)
    assert any('PREDICTED - UNEXECUTED' in text.value for text in app.markdown)
    assert any('RECORDED REFERENCE' in text.value for text in app.markdown)
    horizon=next(s for s in app.selectbox if s.label=='Prediction horizon');horizon.set_value(3).run(timeout=20)
    assert not app.exception and any('Recorded prediction errors by horizon' in h.value for h in app.subheader)
