import pytest
from fastapi.testclient import TestClient
from src.api.main import create_app
from src.env import ManufacturingEnv
from src.rl.phase5.demo import scenario
from src.rl.phase5.bank import candidate,geometry
from src.rl.phase5.benchmark import FinalCurriculumEnv
from src.rl.phase2.curriculum import CurriculumEnv,make_scenario

def test_large_demo_uses_existing_contract_and_supported_astar_only_geometry():
    s=scenario();assert s.grid_shape==(16,16) and len(s.tasks)==4 and s.max_steps==250
    env=ManufacturingEnv(scenario=s);obs,_=env.reset();assert obs['grid'].shape==(16,16,8)
    assert [t.status for t in env.tasks]==['pending']*4
    env.close()

def test_final_override_is_scoped_and_original_development_guard_remains():
    s=make_scenario(1,'final_id',0)
    with pytest.raises(PermissionError):CurriculumEnv(1,fixed_scenario=s).reset()
    env=FinalCurriculumEnv(1,fixed_scenario=s);obs,_=env.reset();assert env.tasks[0].status=='picked' and env.execution_budget==24
    assert obs['grid'].shape==(4,4,8);env.close()
    with pytest.raises(ValueError):FinalCurriculumEnv(3,fixed_scenario=make_scenario(3,'final_id',0)).reset()

def test_independent_geometry_excludes_events_budget_and_identity():
    from dataclasses import replace
    s=candidate(0,'primary');other=replace(s,scenario_id='another',max_steps=100,dynamic_events=())
    assert geometry(s)==geometry(other) and s.observation_mode=='partial'

def test_saved_demo_and_final_evidence_are_read_only(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('Viewing records must never execute simulation')
    monkeypatch.setattr(ManufacturingEnv,'step',forbidden)
    c=TestClient(create_app());response=c.get('/product/demo')
    assert response.status_code==200 and response.json()['episode_result']['controller']['effective_controller']=='astar'
    evidence=c.get('/product/evidence').json();assert any(g['id']=='final_primary' for g in evidence['groups'])

def test_built_local_server_retains_api_and_has_explicit_missing_build(tmp_path):
    from src.api.local import create_local_app
    c=TestClient(create_local_app(tmp_path));assert c.get('/api/health').status_code==200
    assert c.get('/mission').status_code==503 and c.get('/unknown').status_code==404
    (tmp_path/'index.html').write_text('<html>Local built frontend</html>',encoding='utf-8')
    assert c.get('/planning').status_code==200
