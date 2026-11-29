"""Create immutable historical snapshot before source rehabilitation."""
from pathlib import Path
import hashlib, importlib.metadata as metadata, json, subprocess, sys, zipfile
ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / 'artifacts/historical_v1'
DEST.mkdir(parents=True, exist_ok=True)
if (DEST / 'baseline_manifest.json').exists():
    raise SystemExit('Baseline exists; refusing to replace it')
tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
paths = {p for p in tracked if p and (ROOT / p).is_file()}
for folder in ['models', 'results', 'reports']:
    paths.update(p.relative_to(ROOT).as_posix() for p in (ROOT / folder).rglob('*')
                 if p.is_file() and 'rehabilitation_phase1' not in p.parts)
entries = {}
with zipfile.ZipFile(DEST / 'snapshot.zip', 'x', compression=zipfile.ZIP_DEFLATED) as archive:
    for name in sorted(paths):
        data = (ROOT / name).read_bytes()
        entries[name] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        archive.writestr(name, data)
packages = {}
for name in ['numpy', 'pandas', 'matplotlib', 'gymnasium', 'stable-baselines3', 'torch',
             'fastapi', 'starlette', 'uvicorn', 'streamlit', 'pytest', 'httpx', 'pydantic', 'PyYAML', 'pillow']:
    packages[name] = metadata.version(name)
original = json.loads((ROOT / 'reports/evidence/preservation_before.json').read_text())
audit_differences = [p for p, record in original.items() if entries[p]['sha256'] != record['sha256']]
manifest = {
    'version': 'historical_v1', 'date': '2026-11-29',
    'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
    'branch_before': subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT).decode().strip(),
    'status_before': subprocess.check_output(['git', 'status', '--porcelain=v1'], cwd=ROOT).decode(),
    'python': sys.version, 'executable': sys.executable, 'packages': packages,
    'differences_from_audited_files': audit_differences,
    'checkpoint_assessment': 'Historical unsuccessful PPO controller; NOT an accepted navigation model.',
    'checkpoint_runtime': {'python': '3.13.13', 'numpy': '2.4.4', 'gymnasium': '1.2.3',
                           'stable-baselines3': '2.8.0', 'torch': '2.12.0+cpu'},
    'observation': {'schema': 'historical_v1', 'shape': [10, 10, 4], 'dtype': 'float32',
                    'channels': ['merged occupancy', 'all pending pickups', 'active picked-task dropoff', 'robot']},
    'action': {'schema': 'grid_actions_v1', 'actions': {'0': 'up', '1': 'down', '2': 'left', '3': 'right', '4': 'stay'}},
    'reward': {'version': 'reward_v1', 'time': -0.1, 'collision': -5.0, 'pickup': 1.0, 'delivery': 10.0},
    'files': entries,
    'snapshot_sha256': hashlib.sha256((DEST / 'snapshot.zip').read_bytes()).hexdigest(),
}
assert not audit_differences, audit_differences
with zipfile.ZipFile(DEST / 'snapshot.zip') as archive:
    assert all(hashlib.sha256(archive.read(p)).hexdigest() == v['sha256'] for p, v in entries.items())
(DEST / 'baseline_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
(DEST / '.gitignore').write_text('snapshot.zip\n', encoding='utf-8')
(DEST / 'README.md').write_text('# Historical v1 baseline\n\nThe original unsuccessful PPO controller, results, source and complete audit are preserved in `snapshot.zip` (intentionally excluded from Git). Original model/results/report files also remain in place. Inspect archive members using Python zipfile; verify against baseline_manifest.json. Never train into or replace this snapshot.\n', encoding='utf-8')
print(json.dumps({'preserved_files': len(entries), 'archive_bytes': (DEST / 'snapshot.zip').stat().st_size,
                  'commit': manifest['commit'], 'differences_from_audit': audit_differences}, indent=2))
