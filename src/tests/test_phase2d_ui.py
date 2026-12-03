"""Renderer, replay, transport and session checks without any PPO learning."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import xml.etree.ElementTree as ET
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest
from src.api.main import create_app
from src.dashboard.visuals import render_state_svg
from src.dashboard.playback import Playback,state_for
from src.domain import DynamicEvent,ScenarioRole,Task
from src.env import ManufacturingEnv
from src.rl.phase2.protocol import ROOT
from src.tests.ui_navigation import navigate

def test_metadata_reader_allows_atomic_replacement_during_read(tmp_path):
    import json
    from src.dashboard.metadata_io import open_snapshot,read_json
    target=tmp_path/'state.json';replacement=tmp_path/'replacement.json'
    target.write_text(json.dumps({'version':1}),encoding='utf-8')
    replacement.write_text(json.dumps({'version':2}),encoding='utf-8')
    with open_snapshot(target) as snapshot:
        replacement.replace(target)
        assert json.load(snapshot)=={'version':1}
    assert read_json(target)=={'version':2}

def test_svg_overlapping_robot_goal_dynamic_and_history_markers(scenario):
    scenario=replace(scenario,initial_robot=(0,1),dynamic_events=(DynamicEvent(1,(0,1),3),))
    env=ManufacturingEnv(scenario=scenario);env.reset();env.step(4)
    svg=render_state_svg(env.snapshot())
    ET.fromstring(svg)
    for marker in ('robot','dynamic','pickup','delivery','active-goal','carrying'):
        assert f'data-marker="{marker}"' in svg
    assert 'X R' in svg and '<svg' in svg and 'viewBox' in svg

def test_playback_pause_resume_step_reset_are_data_only_and_session_local():
    a,b=Playback(),Playback()
    a.apply('resume',5,now=0.);assert a.tick(5,.5,now=.49)==0
    assert a.tick(5,.5,now=.5)==1
    a.apply('pause',5);assert a.tick(5,.5,now=10.)==1
    a.apply('step',5);assert a.cursor==2 and not a.playing
    a.apply('reset',5);assert a.cursor==0 and a.generation==1
    a.apply('stop',5);assert b.cursor==0 and not b.playing
    with pytest.raises(ValueError):a.apply('train',5)

def test_replay_exact_states_do_not_recompute_outcomes(service,scenario):
    result=service.run_scenario(scenario,persist=False).to_dict()
    before=repr(result)
    assert state_for(result,0).robot_pos==scenario.initial_robot
    assert state_for(result,len(result['trajectory'])).to_dict()==result['final_state']
    assert repr(result)==before
    with pytest.raises(ValueError):state_for(result,len(result['trajectory'])+1)

@pytest.mark.parametrize('page',['Overview','Simulation','Controller comparison','Experiment lab','Diagnostics','Settings'])
def test_every_navigation_page_is_functional(page):
    app=AppTest.from_file(str(ROOT/'src/dashboard/dashboard.py'),default_timeout=30).run()
    navigate(app,page)
    assert not app.exception and not app.error
    assert app.header or app.subheader

def test_repeated_replay_controls_do_not_repeat_missions(service,monkeypatch):
    import src.service
    monkeypatch.setattr(src.service,'ExecutionService',lambda:service)
    calls=[];original=service.run_command
    def record(*args,**kwargs):calls.append(1);return original(*args,**kwargs)
    monkeypatch.setattr(service,'run_command',record)
    app=AppTest.from_file(str(ROOT/'src/dashboard/dashboard.py'),default_timeout=30).run()
    app.button[0].click().run();assert len(calls)==1 and not app.exception
    next(b for b in app.button if b.label=='Reset replay').click().run()
    assert len(calls)==1 and app.slider[-1].value==0
    next(b for b in app.button if b.label=='Single step').click().run()
    assert len(calls)==1 and app.slider[-1].value==1
    next(b for b in app.button if b.label=='Stop playback').click().run()
    assert len(calls)==1 and not app.exception
    other=AppTest.from_file(str(ROOT/'src/dashboard/dashboard.py'),default_timeout=30).run()
    assert 'last_result' not in other.session_state

def test_invalid_configured_mission_is_explained_without_execution():
    app=AppTest.from_file(str(ROOT/'src/dashboard/dashboard.py'),default_timeout=30).run()
    app.selectbox[0].select('Configured benchmark').run()
    app.text_input[0].set_value('999,999').run()
    assert app.error and not app.exception
    assert 'Invalid explicit mission' in app.error[0].value

def test_explicit_scenario_asgi_parity_role_priority_and_request_isolation(service,scenario):
    client=TestClient(create_app(service));request={'scenario':scenario.to_dict(),'controller':'astar'}
    response=client.post('/scenarios/run',json=request)
    assert response.status_code==200 and response.json()['episode_result']==service.run_scenario(scenario,persist=False).to_dict()
    final=replace(scenario,role=ScenarioRole.FINAL_TEST)
    assert client.post('/scenarios/run',json={**request,'scenario':final.to_dict()}).status_code==422
    assert client.post('/scenarios/run',json={**request,'controller':'ppo'}).status_code==409
    wrong=replace(scenario,tasks=(Task('a','A',(0,1),(0,2),1),Task('b','B',(0,1),(0,2),3)))
    assert client.post('/scenarios/run',json={**request,'scenario':wrong.to_dict()}).status_code==422
    with ThreadPoolExecutor(max_workers=3) as pool:
        statuses=list(pool.map(lambda _:client.post('/scenarios/run',json=request).status_code,range(4)))
    assert statuses==[200]*4

def test_comparison_development_evaluation_is_bounded_and_real():
    app=AppTest.from_file(str(ROOT/'src/dashboard/dashboard.py'),default_timeout=30).run()
    navigate(app,'Controller comparison')
    next(b for b in app.button if b.label=='Evaluate permitted development scenario').click().run()
    assert not app.exception and not app.error
    payload=app.session_state['comparison_result']
    assert payload['aggregate']['episodes']==1 and payload['aggregate']['fallback_count']==0
    assert len(payload['episodes'])==1 and payload['measured_wall_ms']>0

def test_unexpected_backend_error_is_safe_and_does_not_poison_session(service,monkeypatch):
    import src.service
    monkeypatch.setattr(src.service,'ExecutionService',lambda:service)
    original=service.run_command
    def fail(*args,**kwargs):raise RuntimeError('private implementation failure at C:/Users/private/resource')
    monkeypatch.setattr(service,'run_command',fail)
    app=AppTest.from_file(str(ROOT/'src/dashboard/dashboard.py'),default_timeout=30).run()
    app.button[0].click().run()
    assert app.error and not app.exception and 'C:/' not in app.error[0].value
    monkeypatch.setattr(service,'run_command',original)
    app.button[0].click().run()
    assert not app.exception and not app.error and app.session_state['last_result']['episode_result']['success']
