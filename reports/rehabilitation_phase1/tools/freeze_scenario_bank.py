"""Finalize metadata after Phase 1 schema review; no rollout or scenario-condition changes."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from src.domain import Scenario
from src.scenarios import scenario_fingerprint
directory=ROOT/'scenarios/v2'
manifest=json.loads((directory/'manifest.json').read_text())
if manifest.get('frozen'):
    raise SystemExit('Bank is already frozen; refusing to change it')
for entry in manifest['files']:
    path=directory/entry['path'];data=json.loads(path.read_text())
    # Only add metadata identifying the already explicit benchmark generation mode.
    assert 'operating_mode' not in data
    data['operating_mode']='benchmark';data['command']=None
    scenario=Scenario.from_dict(data)
    path.write_text(json.dumps(scenario.to_dict(),indent=2),encoding='utf-8')
    entry['sha256']=scenario_fingerprint(scenario)
manifest.update(frozen=True,freeze_date='2026-11-29',
                schema_note='Metadata finalized before rollout use; starts, tasks, geometry, budgets, seeds and schedules unchanged.')
(directory/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Frozen',len(manifest['files']),'scenarios. No rollout executed.')
