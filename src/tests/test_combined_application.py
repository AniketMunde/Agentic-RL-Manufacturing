"""API/UI acceptance and compatibility, using a clearly synthetic untrained fixture."""
import json
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest
from src.api.main import create_app
from src.execution import ControllerUnavailableError
from src.rl.combined.application import CurriculumService
from src.rl.combined.control import atomic,read
from src.rl.phase2.protocol import ROOT,sha256
from src.rl.phase2.pilot import make_vector,build_model
from src.rl.phase2.curriculum import CurriculumEnv

@pytest.fixture
def curriculum(tmp_path):
    # No PPO.learn. This fixture tests loading/provenance, never learned success.
    settings=read(ROOT/'reports/rehabilitation_phase2/protocol_v1.json')['ppo']
    vector=make_vector(1,101,settings)
    model=build_model(vector,101,settings);path=tmp_path/'fixture.zip';model.save(path);vector.close()
    env=CurriculumEnv(1)
    atomic(path.with_suffix('.manifest.json'),{'sha256':sha256(path),'curriculum_stage':1,
        'observation_contract':env.observation_contract(),'training_seed':101,'experiment':'fixture',
        'environment_version':'manufacturing_v2_curriculum_finite_v1'})
    registry=tmp_path/'registry.json'
    atomic(registry,{'decisions':{'phase2b':'PASS','fixture':'PASS','stage3':'FAIL'},'runs':[
        {'experiment':'fixture','stage':1,'training_seed':101,'selected_checkpoint':str(path),
         'selected_sha256':sha256(path),'selected_validation':{'success_rate':0.}},
        {'experiment':'stage3','stage':3,'training_seed':101,'selected_checkpoint':str(path),
         'selected_sha256':sha256(path),'selected_validation':{'success_rate':0.}}]})
    env.close();return CurriculumService(registry,tmp_path/'executions')

def test_catalog_excludes_failed_and_policy_scope_is_strict(curriculum):
    assert len(curriculum.catalog())==1
    with pytest.raises(ControllerUnavailableError):curriculum.run(stage=3,training_seed=101,scenario_seed=3300000)
    with pytest.raises(ValueError):curriculum.run(stage=1,training_seed=101,scenario_seed=1400000)
    classical=curriculum.run(stage=1,training_seed=101,scenario_seed=1300000,controller='astar',persist=False)
    assert classical['episode_result']['success'] and not classical['episode_result']['controller']['fallback_occurred']
    ppo=curriculum.run(stage=1,training_seed=101,scenario_seed=1300000,persist=False)
    metadata=ppo['episode_result']['controller']
    assert metadata['requested_controller']==metadata['effective_controller']=='ppo'
    assert metadata['configuration']['curriculum_stage']==1 and metadata['checkpoint_identity']
    assert not metadata['fallback_occurred'] and ppo['training_performed'] is False

def test_api_uses_same_canonical_result_and_rejects_unsupported_requests(curriculum,service):
    client=TestClient(create_app(service,curriculum_service=curriculum))
    assert len(client.get('/curriculum/catalog').json()['policies'])==1
    request={'stage':1,'training_seed':101,'scenario_seed':1300000,'controller':'ppo'}
    response=client.post('/curriculum/run',json=request)
    assert response.status_code==200 and response.json()==curriculum.run(**request,persist=False)
    assert client.post('/curriculum/run',json={**request,'stage':3}).status_code==409
    assert client.post('/curriculum/run',json={**request,'scenario_seed':1400000}).status_code==422
    assert client.post('/curriculum/run',json={**request,'allow_fallback':True}).status_code==422
    assert client.get('/curriculum/scenarios/3').status_code==422

def test_missing_or_changed_checkpoint_never_falls_back(curriculum):
    path=curriculum.catalog()[0]['checkpoint']
    with open(path,'ab') as handle:handle.write(b'changed')
    with pytest.raises(ControllerUnavailableError,match='SHA-256'):
        curriculum.run(stage=1,training_seed=101,scenario_seed=1300000)

def test_dashboard_accepted_policy_replay_matches_backend(curriculum,monkeypatch):
    import src.rl.combined.application
    monkeypatch.setattr(src.rl.combined.application,'CurriculumService',lambda:curriculum)
    app=AppTest.from_file(str(ROOT/'src/dashboard/dashboard.py'),default_timeout=30).run()
    app.selectbox[0].select('Accepted curriculum replay').run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    payload=app.session_state['curriculum_result']
    expected=curriculum.run(stage=1,training_seed=101,scenario_seed=1300000,persist=False)
    assert payload==expected
    assert payload['episode_result']['controller']['effective_controller']=='ppo'
    app.slider[0].set_value(0).run();assert not app.exception
