from collections import Counter
from pathlib import Path
import json
from src.scenarios import load_scenario,scenario_fingerprint
from src.domain import ScenarioRole


def test_frozen_split_roles_fingerprints_and_disjoint_seeds():
    root=Path(__file__).resolve().parents[2]/'scenarios/v2'
    manifest=json.loads((root/'manifest.json').read_text())
    assert manifest['frozen']
    assert Counter(entry['role'] for entry in manifest['files'])=={'development':8,'training':32,'validation':8,'final_test':16}
    assert len({entry['seed'] for entry in manifest['files']})==64
    assert len({entry['scenario_id'] for entry in manifest['files']})==64
    for entry in manifest['files']:
        if entry['role']=='final_test':
            assert not (root/entry['path']).exists(), 'Held-out contents must not be distributed'
            assert len(entry['sha256'])==64
            continue
        scenario=load_scenario(root/entry['path'])
        assert scenario_fingerprint(scenario)==entry['sha256']
        assert scenario.role==ScenarioRole(entry['role']) and scenario.seed==entry['seed']
        assert scenario.operating_mode=='benchmark' and scenario.command is None
