"""Read-only frontend integration preserves historical metrics and API contracts."""
from fastapi.testclient import TestClient
from src.api.main import create_app
from src.api.product import evidence
from src.rl.phase4.service import OUT
from src.rl.combined.control import read

def test_product_evidence_matches_frozen_results_without_executing_simulator(monkeypatch):
    from src.env import ManufacturingEnv
    def forbidden(*args,**kwargs):raise AssertionError('Read-only evidence must not simulate')
    monkeypatch.setattr(ManufacturingEnv,'step',forbidden)
    evidence.cache_clear();client=TestClient(create_app());response=client.get('/product/evidence')
    assert response.status_code==200
    value=response.json();old=read(OUT/'metrics.json');groups={g['id']:g for g in value['groups']}
    assert not value['planning_accepted']
    for row in groups['planning_all']['rows']:
        original=old['summaries'][row['method']]
        assert row['success']==original['success_rate'] and row['latency']==original['latency_p95_ms']
    assert 'navigation_id' in groups and 'navigation_cross' in groups and 'temporal' in groups
    assert len(value['groups'])<40 and all(len(g['rows'])<30 for g in value['groups'])
    text=response.text
    assert 'C:\\' not in text and 'checkpoint_path' not in text

def test_product_catalog_redacts_paths_and_retains_existing_openapi():
    client=TestClient(create_app());response=client.get('/product/catalog');assert response.status_code==200
    for profile in response.json()['profiles']:
        assert 'checkpoint' not in profile and len(profile['checkpoint_sha256'])==64
        assert profile['stage'] in (1,2)
    paths=client.get('/openapi.json').json()['paths']
    assert {'/health','/run_episode','/planning/run','/curriculum/run','/product/evidence'}<=paths.keys()
