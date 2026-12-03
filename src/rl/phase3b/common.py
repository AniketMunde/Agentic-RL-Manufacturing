import json,os,subprocess,time
from contextlib import contextmanager
from pathlib import Path
from ..combined.control import read,atomic,exclusive
from ..phase2.protocol import ROOT,sha256,source_hash

OUT=ROOT/'reports/phase3b';RAW=ROOT/'runs/phase3b';SEEDS=(101,202,303)
CAPS={'collection':40000,'evaluation':30000}
def emit(**v):print(json.dumps(v,allow_nan=False),flush=True)
def sources():
    paths=['experiments/run_phase3b.py','src/env/manufacturing_env.py','src/env/transition.py','src/rl/phase3b/common.py','src/rl/phase3b/state.py','src/rl/phase3b/study.py','src/rl/phase3b/evaluate.py','src/rl/phase3b/planning.py']
    return {p:source_hash(ROOT/p) for p in paths}
def protocol():
    p=read(OUT/'protocol.json');assert sha256(OUT/'protocol.json')==read(OUT/'protocol_digest.json')['sha256']
    assert p['source_hashes']==sources(),'Frozen scientific source changed'
    return p
def available(kind):
    return CAPS[kind]-sum(r['actual'] if r['status']=='complete' else r['reserved'] for r in read(OUT/'budget.json')['tasks'] if r['kind']==kind)
class Ticket:
    def __init__(self,name,kind,reserved):
        book=read(OUT/'budget.json');assert not any(r['name']==name for r in book['tasks']),'Completed/reserved task must not be repeated'
        assert all(r['status']=='complete' for r in book['tasks']),'Unresolved task blocks automatic restart'
        assert reserved<=available(kind)
        self.name=name;self.wall=time.perf_counter();self.cpu=time.process_time()
        book['tasks'].append(dict(name=name,kind=kind,reserved=reserved,actual=0,status='active'));atomic(OUT/'budget.json',book)
    def finish(self,actual,path=None,**extra):
        book=read(OUT/'budget.json');r=next(r for r in book['tasks'] if r['name']==self.name);assert 0<=actual<=r['reserved'] and r['status']=='active'
        r.update(status='complete',actual=int(actual),wall_seconds=time.perf_counter()-self.wall,cpu_seconds=time.process_time()-self.cpu,**extra)
        if path:r.update(path=Path(path).relative_to(ROOT).as_posix(),sha256=sha256(path))
        atomic(OUT/'budget.json',book)
def preserve():
    from ..phase2d.protocol import preservation
    n=preservation();old=read(ROOT/'reports/rehabilitation_phase2d/evidence/artifact_index.json')['files']
    for r in old:assert sha256(ROOT/r['path'])==r['sha256']
    for name in ('rehabilitation_phase2e','rehabilitation_phase2f'):
        data=read(ROOT/'reports'/name/'validation.json')
        for r in data.get('checkpoints',data.get('artifacts',[])):
            assert sha256(ROOT/r.get('checkpoint',r.get('path')))==r['sha256']
    data=read(ROOT/'reports/rehabilitation_phase2e/dataset.json');assert sha256(ROOT/data['file'])==data['sha256']
    changed=subprocess.check_output(['git','-c','core.safecrlf=false','diff','--name-only','--diff-filter=MDRT','66dce57','--','src','experiments','scenarios','reports','.gitignore','requirements.txt'],cwd=ROOT).decode().splitlines()
    assert set(changed)<={'src/env/manufacturing_env.py','src/dashboard/world_model.py'},changed
    return {'protected_files':n,'phase2d_raw_artifacts':len(old),'phase2e_checkpoints':15,'phase2f_artifacts':28,'historical_phase3a_failure_preserved':True}
@contextmanager
def lock():
    RAW.mkdir(parents=True,exist_ok=True);p=RAW/'ACTIVE.lock'
    with p.open('x') as stream:json.dump({'pid':os.getpid()},stream)
    try:yield
    finally:p.unlink()
