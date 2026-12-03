"""Existing evidence manifests, with the explicitly authorized README replacement."""
import hashlib,subprocess
from ..phase2.protocol import ROOT,sha256
from ..combined.control import read
BASE='c6e9561b6d30c57683de59f916825c38ccc0acd6'
def git(*args):return subprocess.check_output(['git','-c','core.safecrlf=false',*args],cwd=ROOT)
def protected():
    entries=read(ROOT/'reports/rehabilitation_phase2d/evidence/preservation_manifest.json')
    for path,digest in entries.items():
        if path=='README.md':
            assert hashlib.sha256(git('show',BASE+':README.md')).hexdigest()==digest,'Historical README object changed'
        else:assert sha256(ROOT/path)==digest,path
    return len(entries)
def combined():
    data=read(ROOT/'reports/rehabilitation_phase2_combined/evidence/protected_manifest.json');entries=data.get('files',data)
    if isinstance(entries,dict):entries=[{'path':k,'sha256':v} for k,v in entries.items()]
    for r in entries:
        actual=hashlib.sha256(git('show',BASE+':README.md')).hexdigest() if r['path']=='README.md' else sha256(ROOT/r['path'])
        assert actual==r['sha256'],r['path']
    return len(entries)
def verify():
    n=protected();combined();old=read(ROOT/'reports/rehabilitation_phase2d/evidence/artifact_index.json')['files']
    for r in old:assert sha256(ROOT/r['path'])==r['sha256'],r['path']
    counts={}
    for phase in ('rehabilitation_phase2e','rehabilitation_phase2f','phase3b'):
        rows=read(ROOT/'reports'/phase/'validation.json');artifacts=rows.get('checkpoints',rows.get('artifacts',[]))
        for r in artifacts:assert sha256(ROOT/r.get('checkpoint',r.get('path',r.get('file'))))==r['sha256']
        counts[phase]=len(artifacts)
    d=read(ROOT/'reports/rehabilitation_phase2e/dataset.json');assert sha256(ROOT/d['file'])==d['sha256']
    from ..phase4.benchmark import validate as prior
    from .benchmark import validate
    prior();validate()
    refs=read(ROOT/'reports/phase4/validation.json')['historical_preservation']['historical_refs_verified']
    refs['rehabilitation/production-frontend']=BASE
    for ref,head in refs.items():assert git('rev-parse',ref).decode().strip()==head,ref
    release=ROOT/'runs/publication_release'
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=release).decode().strip()
    return {'protected_files':n,'README_exception':'Explicit Phase5 update; exact historical bytes verified from c6e9561 Git object','phase2d_raw_artifacts':len(old),'artifact_counts':counts,'historical_refs_verified':True,'existing_release_unchanged':True}
