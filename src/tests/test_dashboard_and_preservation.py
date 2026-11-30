from pathlib import Path
import hashlib
import json
import zipfile
from streamlit.testing.v1 import AppTest
import pytest
from dataclasses import replace
from src.domain import DynamicEvent
from src.env import ManufacturingEnv

ROOT=Path(__file__).resolve().parents[2]


def test_headless_streamlit_actual_mission_matches_backend(service,monkeypatch):
    import src.service
    monkeypatch.setattr(src.service,'ExecutionService',lambda:service)
    app=AppTest.from_file(str(ROOT/'src/dashboard/dashboard.py'),default_timeout=30).run()
    assert not app.exception
    app.text_input[0].set_value('Move item B from Warehouse D to Inspection C')
    app.button[0].click().run()
    assert not app.exception and not app.error
    actual=app.session_state['last_result']
    expected=service.run_command('Move item B from Warehouse D to Inspection C',seed=0,max_steps=200,persist=False)
    assert actual==expected and actual['episode_result']['success']
    assert actual['episode_result']['final_state']['robot_pos']==[2,2]


def test_headless_dashboard_ppo_is_not_silently_used(service,monkeypatch):
    import src.service
    monkeypatch.setattr(src.service,'ExecutionService',lambda:service)
    app=AppTest.from_file(str(ROOT/'src/dashboard/dashboard.py'),default_timeout=30).run()
    app.checkbox[0].check();app.button[0].click().run()
    assert not app.exception and app.error and 'historical v1' in app.error[0].value
    app.checkbox[1].check();app.button[0].click().run()
    assert not app.exception and not app.error
    result=app.session_state['last_result']['episode_result']
    assert result['controller']['requested_controller']=='ppo' and result['controller']['effective_controller']=='astar'
    assert result['controller']['fallback_occurred']


@pytest.mark.private_archive
def test_original_artifacts_and_audit_hashes_unchanged(request):
    archive_root=request.config.getoption('--research-archive')
    if archive_root is None:
        pytest.skip('Private archive intentionally excluded; enable with --research-archive=<research-checkout>')
    research_root=Path(archive_root).resolve()
    directory=research_root/'artifacts/historical_v1'
    manifest=json.loads((directory/'baseline_manifest.json').read_text())
    assert manifest['differences_from_audited_files']==[]
    assert 'unsuccessful' in manifest['checkpoint_assessment']
    assert hashlib.sha256((directory/'snapshot.zip').read_bytes()).hexdigest()==manifest['snapshot_sha256']
    protected={p:v for p,v in manifest['files'].items() if p.startswith(('reports/','models/','results/'))}
    for path,record in protected.items():
        assert hashlib.sha256((research_root/path).read_bytes()).hexdigest()==record['sha256'],path
    with zipfile.ZipFile(directory/'snapshot.zip') as archive:
        for path,record in manifest['files'].items():
            assert hashlib.sha256(archive.read(path)).hexdigest()==record['sha256'],path


def test_dashboard_does_not_hide_a_block_under_robot(scenario):
    from src.dashboard.dashboard import render_grid_html
    sc=replace(scenario,dynamic_events=(DynamicEvent(1,(0,0),3),))
    env=ManufacturingEnv(scenario=sc);env.reset();env.step(4)
    assert 'X R' in render_grid_html(env.snapshot())
