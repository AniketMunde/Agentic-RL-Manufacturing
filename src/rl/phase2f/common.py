import json,os,subprocess,time
from contextlib import contextmanager
from pathlib import Path
from ..combined.control import read,atomic,exclusive
from ..phase2.protocol import ROOT,sha256,source_hash

OUT=ROOT/'reports/rehabilitation_phase2f'
RAW=ROOT/'runs/phase2f'
SEEDS=(101,202,303)
CAPS={'a_collection':45000,'a_evaluation':90000,'b_collection':60000,'b_evaluation':60000}

def emit(**values):print(json.dumps(values,allow_nan=False),flush=True)

def hashes(names):return {name:source_hash(ROOT/name) for name in names}

def freeze(part,config,names):
    OUT.mkdir(parents=True,exist_ok=True);RAW.mkdir(parents=True,exist_ok=True)
    config={**config,'source_hashes':hashes(names),'parent_commit':'7a51b8b39d975299212d2e22eae9c7b8cc596e12'}
    path=OUT/f'protocol_{part}.json';exclusive(path,config)
    exclusive(OUT/f'protocol_{part}_digest.json',{'sha256':sha256(path)})
    if not (OUT/'budget.json').exists():exclusive(OUT/'budget.json',{'caps':CAPS,'tasks':[]})
    return config

def protocol(part,allow_poststudy_verification_fix=False):
    path=OUT/f'protocol_{part}.json';p=read(path)
    if sha256(path)!=read(OUT/f'protocol_{part}_digest.json')['sha256']:raise PermissionError('Frozen protocol changed')
    actual=hashes(p['source_hashes'])
    if actual!=p['source_hashes']:
        if not allow_poststudy_verification_fix:raise PermissionError('Frozen source changed; completed study permits validation only')
        patch=read(OUT/'source_maintenance.json');name='src/rl/phase2f/common.py'
        assert {k for k in actual if actual[k]!=p['source_hashes'][k]}=={name}
        assert actual[name]==patch['corrected_source_hash'] and p['source_hashes'][name]==patch['training_source_hash']
        assert source_hash(ROOT/patch['archived_training_source'])==p['source_hashes'][name]
        assert all(t['status']=='complete' for t in read(OUT/'budget.json')['tasks'])
    return p

def available(kind):
    tasks=read(OUT/'budget.json')['tasks']
    return CAPS[kind]-sum(r['actual'] if r['status']=='complete' else r['reserved'] for r in tasks if r['kind']==kind)

class Ticket:
    def __init__(self,name,kind,reserved):
        data=read(OUT/'budget.json')
        if any(r['name']==name for r in data['tasks']):raise PermissionError('Task already reserved; reuse completed evidence or reconcile interruption')
        if any(r['status']!='complete' for r in data['tasks']):raise PermissionError('Unresolved prior task')
        if reserved>available(kind):raise PermissionError('Authorized interaction budget exhausted')
        self.name=name;self.started=time.perf_counter();self.cpu=time.process_time()
        data['tasks'].append({'name':name,'kind':kind,'reserved':reserved,'actual':0,'status':'active'})
        atomic(OUT/'budget.json',data)
    def finish(self,actual,artifact=None,**extra):
        data=read(OUT/'budget.json');row=next(r for r in data['tasks'] if r['name']==self.name)
        assert row['status']=='active' and 0<=actual<=row['reserved']
        row.update(status='complete',actual=int(actual),wall_seconds=time.perf_counter()-self.started,cpu_seconds=time.process_time()-self.cpu,**extra)
        if artifact:row.update(artifact=Path(artifact).relative_to(ROOT).as_posix(),sha256=sha256(artifact))
        atomic(OUT/'budget.json',data)

def completed(name):
    rows=[r for r in read(OUT/'budget.json')['tasks'] if r['name']==name]
    if not rows:return False
    row=rows[0]
    if row['status']!='complete':raise PermissionError('Interrupted reservation; no automatic restart')
    if row.get('artifact') and sha256(ROOT/row['artifact'])!=row['sha256']:raise PermissionError('Completed artifact changed')
    return True

def preserve():
    from ..phase2d.protocol import preservation
    n=preservation();old=ROOT/'reports/rehabilitation_phase2d/evidence/artifact_index.json'
    for row in read(old)['files']:
        assert sha256(ROOT/row['path'])==row['sha256'],row['path']
    prior=read(ROOT/'reports/rehabilitation_phase2e/validation.json')
    for row in prior['checkpoints']:assert sha256(ROOT/row['checkpoint'])==row['sha256']
    data=read(ROOT/'reports/rehabilitation_phase2e/dataset.json');assert sha256(ROOT/data['file'])==data['sha256']
    changed=subprocess.check_output(['git','diff','--name-only','--diff-filter=MDRT','7a51b8b','--','src','experiments','scenarios','reports','.gitignore','requirements.txt'],cwd=ROOT).decode().splitlines()
    allowed={'src/dashboard/dashboard.py','src/dashboard/theme.py'}
    assert set(changed)<=allowed,changed
    return {'protected_files':n,'phase2d_raw_artifacts':len(read(old)['files']),'phase2e_checkpoints':len(prior['checkpoints']),'phase2e_dataset_verified':True}

@contextmanager
def lock():
    RAW.mkdir(exist_ok=True,parents=True);path=RAW/'ACTIVE.lock'
    with path.open('x') as stream:json.dump({'pid':os.getpid()},stream)
    try:yield
    finally:path.unlink()
