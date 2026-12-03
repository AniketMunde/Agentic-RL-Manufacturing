"""Bounded non-neural predictive planning and canonical service contracts."""
import copy
import numpy as np
import pytest
from fastapi.testclient import TestClient
from src.api.main import create_app
from src.env import ManufacturingEnv
from src.rl.phase4.planner import ParticlePlanner,environmental_futures
from src.rl.phase4.bank import make_case
from src.rl.phase4.service import PlanningService,ROOT
from src.rl.combined.control import read

def rates():return read(ROOT/'reports/phase3b/frequency_baselines.json')

def test_common_random_futures_are_valid_repeatable_and_not_hidden_oracle(monkeypatch):
    _,scene=make_case(0);env=ManufacturingEnv(scenario=scene);obs,_=env.reset()
    def forbidden(*args,**kwargs):raise AssertionError('No simulator lookahead')
    monkeypatch.setattr(ManufacturingEnv,'step',forbidden)
    a=ParticlePlanner(rates(),scene.seed,0.);b=ParticlePlanner(rates(),scene.seed,5.);again=ParticlePlanner(rates(),scene.seed,0.)
    action=a.act(obs);b.act(obs);assert again.act(obs)==action
    for x,y in zip(a._diagnostic_scores[:2],b._diagnostic_scores[:2]):np.testing.assert_array_equal(x,y)
    expected,risk,objective=b._diagnostic_scores;np.testing.assert_allclose(objective,expected+5*risk)
    np.testing.assert_array_equal(a._diagnostic_scores[2],a._diagnostic_scores[0])
    assert a.plans[0]['sampling_seed']==b.plans[0]['sampling_seed']
    assert a.plans[0]['imagined_transitions']==16*155 and a.plans[0]['candidate_count']==125
    assert len(a.plans[0]['candidates'])<=5 and not a.plans[0]['fallback_occurred']

def test_sampling_at_most_one_birth_per_step_excludes_static_cells():
    history=np.zeros((4,6,6),np.uint8);valid=np.array([0,0,0,1]);static=np.zeros((6,6),bool);static[0,0]=1
    values=environmental_futures(history,valid,static,{'birth':.2,'removal':.5,'age_removal':[0,.3,.5,1]},12)
    assert len(values)==16 and all(len(f)==3 for f in values)
    for future in values:
        previous=set()
        for occupied in future:assert (0,0) not in occupied and len(set(occupied)-previous)<=1;previous=set(occupied)

def test_hidden_future_changes_do_not_change_particle_decision():
    from dataclasses import replace
    from src.domain import DynamicEvent
    _,scene=make_case(2);altered=replace(scene,dynamic_events=(DynamicEvent(1,scene.initial_robot,2),))
    a=ManufacturingEnv(scenario=scene);b=ManufacturingEnv(scenario=altered);x,_=a.reset();y,_=b.reset()
    assert all(np.array_equal(x[k],y[k]) for k in x)
    p=ParticlePlanner(rates(),1,5.);q=ParticlePlanner(rates(),1,5.)
    assert p.act(x)==q.act(y) and p.plans[0]['sequence']==q.plans[0]['sequence']

def test_frozen_bank_is_partial_bounded_and_policy_independent():
    for i in (0,24,36,48,60,72,83):
        group,scene=make_case(i);assert scene.observation_mode=='partial' and scene.max_steps<=80
        env_a=ManufacturingEnv(scenario=scene);env_b=ManufacturingEnv(scenario=scene);env_a.reset();env_b.reset()
        for a,b in [(4,0),(3,4),(1,2)]:
            env_a.step(a);env_b.step(b);assert env_a.dynamic_blocks==env_b.dynamic_blocks
    for invalid in (-1,84,True):
        with pytest.raises(ValueError):make_case(invalid)

def test_planning_api_uses_canonical_service_isolated_requests_and_bounded_provenance():
    client=TestClient(create_app());request={'scenario_index':0,'controller':'risk_aware_mpc'}
    response=client.post('/planning/run',json=request);assert response.status_code==200
    payload=response.json();expected=PlanningService().run(**request)
    for key in ('success','steps','collisions','reward','final_state'):assert payload['episode_result'][key]==expected['episode_result'][key]
    p=payload['planning'];assert p['requested_controller']==p['effective_controller']=='risk_aware_mpc' and not p['fallback_occurred']
    assert p['decisions'][0]['selected_action']==payload['episode_result']['trajectory'][0]['action']
    assert len(p['decisions'])<=80 and all(len(p['candidates'])<=5 for p in p['decisions'])
    assert client.post('/planning/run',json={**request,'scenario_index':-1}).status_code==422
    assert client.post('/planning/run',json={**request,'controller':'neural_mpc'}).status_code==422
    assert client.post('/planning/run',json={**request,'risk_coefficient':500}).status_code==422

def test_particle_deadline_stops_before_imagining_or_execution():
    _,scene=make_case(0);env=ManufacturingEnv(scenario=scene);obs,_=env.reset();p=ParticlePlanner(rates(),1,5.,deadline=0.)
    with pytest.raises(RuntimeError,match='wall budget'):p.act(obs)
    assert p.calls==0

@pytest.mark.parametrize('page',['Overview','Mission Control','Predictive Planning','Model Evaluation','Diagnostics'])
def test_five_primary_workspaces_have_working_navigation_and_no_extra_primary_pages(page):
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file('src/dashboard/dashboard.py').run(timeout=30)
    assert app.sidebar.radio[0].options==['Overview','Mission Control','Predictive Planning','Model Evaluation','Diagnostics']
    app.sidebar.radio[0].set_value(page).run(timeout=30)
    assert not app.exception and not app.error
    if page=='Predictive Planning':
        assert any('predicted futures' in c.value for c in app.caption)
        assert any('Predicted occupancy horizon'==s.label for s in app.selectbox)

def test_phase4_ui_execution_replay_and_inspector_use_actual_canonical_actions():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file('src/dashboard/dashboard.py').run(timeout=30)
    app.selectbox[0].set_value('Planning benchmark mission').run(timeout=30)
    next(s for s in app.selectbox if s.label=='Planning controller').set_value('risk_aware_mpc').run(timeout=30)
    next(b for b in app.button if b.label=='Start planning mission').click().run(timeout=30)
    assert not app.exception and not app.error
    payload=app.session_state['phase4_result'];assert payload['episode_result']['success'] and not payload['planning']['fallback_occurred']
    assert payload['planning']['decisions'][0]['selected_action']==payload['episode_result']['trajectory'][0]['action']
    next(b for b in app.button if b.label=='Reset replay').click().run(timeout=30)
    assert next(s for s in app.slider if s.label=='Replay step').value==0
    next(b for b in app.button if b.label=='Single step').click().run(timeout=30)
    assert next(s for s in app.slider if s.label=='Replay step').value==1
    app.sidebar.radio[0].set_value('Predictive Planning').run(timeout=30)
    assert not app.exception and any('Executed first action' in str(w.value) for w in app.json)
