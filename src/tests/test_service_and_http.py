from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import json
import pytest
from fastapi.testclient import TestClient
from src.api.main import create_app
from src.domain import ScenarioRole
from src.rl.evaluate import evaluate_scenarios
from src.scenarios import scenario_fingerprint
from src.utils.metrics import compute_metrics
from src.service import ExecutionService

COMMAND='Move item A from Storage A to Assembly B'


def test_instructions_determine_actual_different_missions(service):
    a=service.run_command(COMMAND,persist=False)['episode_result']
    b=service.run_command('Move item B from Warehouse D to Inspection C',persist=False)['episode_result']
    assert a['success'] and b['success'] and a['mission_id']!=b['mission_id']
    assert a['final_state']['robot_pos']==[0,2] and b['final_state']['robot_pos']==[2,2]
    assert b['final_state']['tasks'][0]['pickup']==[2,0] and b['final_state']['tasks'][0]['item']=='B'


@pytest.mark.parametrize('command',['','pick up something','Move item A from nowhere to Assembly B',
    'Move item A from Storage A to Storage A','Move item A from Storage A to Assembly B with priority 9'])
def test_invalid_commands_do_not_become_random_tasks(service,command):
    with pytest.raises(ValueError):service.run_command(command,persist=False)


def test_priority_and_multiword_location_grounding(service):
    plan=service.plan(COMMAND+'; Move item B from Warehouse D to Inspection C with priority 3')
    assert [t.item for t in plan.tasks]==['B','A'] and [t.priority for t in plan.tasks]==[3,1]


def test_unique_run_directories_preserve_pairing(service,scenario):
    first=service.run_scenario(scenario);second=service.run_scenario(scenario)
    assert first==second
    runs=sorted(service.run_root.iterdir());assert len(runs)==2 and runs[0]!=runs[1]
    for run in runs:
        assert json.loads((run/'scenario.json').read_text())==scenario.to_dict()
        assert json.loads((run/'result.json').read_text())==first.to_dict()
        assert json.loads((run/'run_manifest.json').read_text())['scenario_sha256']==scenario_fingerprint(scenario)


def test_offline_api_and_service_identical_semantics(service,scenario,config,tmp_path):
    _,sc=service.scenario_for_command(COMMAND,seed=12,max_steps=10)
    direct=service.run_scenario(sc,persist=False).to_dict()
    offline=evaluate_scenarios([sc],config=config,run_root=tmp_path,persist=False)
    assert offline['comparisons']['astar']['results'][0]==direct
    with TestClient(create_app(service)) as client:
        response=client.post('/run_episode',json={'command':COMMAND,'seed':12,'max_steps':10})
    assert response.status_code==200,response.text
    assert response.json()['episode_result']==direct


def test_scenario_pairing_and_explicit_evaluation_fallback(service,scenario):
    result=service.evaluate([scenario],controllers=['astar','ppo'],allow_fallback=True,persist=False)
    a=result['comparisons']['astar']['results'][0];b=result['comparisons']['ppo']['results'][0]
    assert a['final_state']==b['final_state'] and a['reward']==b['reward']
    assert [r['action'] for r in a['trajectory']]==[r['action'] for r in b['trajectory']]
    assert b['controller']['requested_controller']=='ppo' and b['controller']['effective_controller']=='astar'
    assert result['comparisons']['ppo']['effective_controllers']==['astar']
    assert result['scenario_fingerprints']==[scenario_fingerprint(scenario)]


def test_final_test_guard(service,scenario):
    heldout=replace(scenario,role=ScenarioRole.FINAL_TEST)
    with pytest.raises(ValueError,match='held-out'):service.run_scenario(heldout,persist=False)
    assert service.run_scenario(heldout,persist=False,allow_final_test=True).role=='final_test'


@pytest.mark.parametrize('body',[{'episodes':0},{'episodes':-1},{'episodes':1.5},{'episodes':True},
    {'episodes':101},{'controllers':['unknown']},{'controllers':['astar','astar']},{'max_steps':0},
    {'command':'nonsense'},{'unexpected':1}])
def test_http_evaluation_invalid_requests_rejected(service,body):
    with TestClient(create_app(service)) as client:
        response=client.post('/evaluate',json=body)
    assert response.status_code==422,response.text


def test_real_http_grounding_and_regression_controller_label(service):
    with TestClient(create_app(service)) as client:
        plan=client.post('/plan',json={'command':COMMAND})
        assert plan.status_code==200 and plan.json()['plan']['tasks'][0]['pickup']==[0,1]
        response=client.post('/evaluate',json={'command':COMMAND,'episodes':2,'use_rl':False,'max_steps':10})
        assert response.status_code==200,response.text
        data=response.json();assert data['agent_type']=='astar' and data['episodes']==2
        assert data['comparisons']['astar']['effective_controllers']==['astar']
        assert all(r['controller']['effective_controller']=='astar' for r in data['comparisons']['astar']['results'])


def test_http_missing_incompatible_model_and_authorized_fallback(service,tmp_path):
    path=tmp_path/'manifestless.zip'
    service._config['rl']['model_path']=str(path)
    with TestClient(create_app(service)) as client:
        rejected=client.post('/run_episode',json={'command':COMMAND,'controller':'ppo'})
        assert rejected.status_code==409 and rejected.json()['fallback_occurred'] is False
        assert 'missing' in rejected.json()['detail']
        path.write_bytes(b'Not model weights; no v2 contract manifest')
        fallback=client.post('/run_episode',json={'command':COMMAND,'controller':'ppo','allow_fallback':True})
        assert fallback.status_code==200,fallback.text
        meta=fallback.json()['episode_result']['controller']
        assert meta['requested_controller']=='ppo' and meta['effective_controller']=='astar' and meta['fallback_occurred']
        assert 'historical v1' in meta['fallback_reason']
        healthy=client.post('/run_episode',json={'command':COMMAND,'controller':'astar'})
        assert healthy.status_code==200 and not healthy.json()['episode_result']['controller']['fallback_occurred']


def test_http_concurrent_request_isolation_and_after_error(service):
    app=create_app(service)
    def request(command):
        with TestClient(app) as client:
            response=client.post('/run_episode',json={'command':command,'seed':2,'max_steps':20})
            assert response.status_code==200,response.text
            return response.json()['episode_result']
    commands=[COMMAND,'Move item B from Warehouse D to Inspection C']*3
    with ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(request,commands))
    assert all(r['success'] for r in results)
    assert [r['final_state']['tasks'][0]['item'] for r in results]==['A','B']*3
    assert all(r['steps']==results[i%2]['steps'] for i,r in enumerate(results))
    with TestClient(app) as client:
        assert client.post('/run_episode',json={'command':'bad instruction'}).status_code==422
    assert request(COMMAND)['success']


def test_metrics_reject_missing_denominators_and_inconsistency():
    with pytest.raises(ValueError):compute_metrics([{'reward':1.}])
    with pytest.raises(ValueError):compute_metrics([dict(reward=1.,steps=1,collisions=0,total_tasks=2,tasks_completed=0,success=True)])
    metrics=compute_metrics([dict(reward=9.,steps=4,collisions=1,total_tasks=2,tasks_completed=1,success=False)])
    assert metrics==dict(success_rate=0.,avg_reward=9.,avg_steps=4.,avg_collisions=1.,task_completion_rate=.5)
    for change in [{'success':.5},{'collisions':5},{'steps':1.5},{'reward':float('nan')}]:
        row=dict(reward=9.,steps=4,collisions=1,total_tasks=2,tasks_completed=1,success=False);row.update(change)
        with pytest.raises(ValueError):compute_metrics([row])


@pytest.mark.parametrize('change',[
    lambda c:c['env'].update(max_steps=0),lambda c:c['env'].update(num_obstacles=99),
    lambda c:c['locations'].update({'outside':[4,4]}),lambda c:c['env'].update(initial_robot=[9,0]),
    lambda c:c['agent'].update(max_retries=-1),lambda c:c['rl'].update(learning_rate=float('nan')),
    lambda c:c['env'].update(unknown=1),lambda c:c.pop('locations')])
def test_malformed_configuration_fails_before_execution(config,change):
    change(config)
    with pytest.raises(ValueError):ExecutionService(config)


def test_request_isolation_after_internal_error(service,monkeypatch):
    import src.service
    original=src.service.select_controller
    def fail(*args,**kwargs):raise RuntimeError('injected controller construction failure')
    with TestClient(create_app(service),raise_server_exceptions=False) as client:
        with monkeypatch.context() as patch:
            patch.setattr(src.service,'select_controller',fail)
            assert client.post('/run_episode',json={'command':COMMAND}).status_code==500
        response=client.post('/run_episode',json={'command':COMMAND})
        assert response.status_code==200 and response.json()['episode_result']['controller']['effective_controller']=='astar'
