"""Allowlisted snapshot into an already-created public-base worktree. No Git writes."""
import hashlib,json,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE='7f1f5a70688f92edd3d16e6f23ffb205e5e02073'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def run():
    target=(ROOT/'runs/phase5_release').resolve()
    assert target.parent==(ROOT/'runs').resolve() and (target/'.git').is_file()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=target).decode().strip()==BASE
    assert not (target/'RELEASE_MANIFEST.json').exists(),'Never overwrite a prepared release'
    names={'.gitattributes','.gitignore','README.md','THIRD_PARTY_NOTICES.md','requirements.txt','config.yaml','start-local.ps1'}
    for folder,suffixes in [('src',{'.py'}),('experiments',{'.py'}),('scenarios',{'.json'})]:
        names.update(p.relative_to(ROOT).as_posix() for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in suffixes and '__pycache__' not in p.parts)
    names.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'frontend').rglob('*') if p.is_file() and not any(x in p.relative_to(ROOT/'frontend').parts for x in ('node_modules','dist','test-results','playwright-report','runs')))
    reports={'rehabilitation_phase2_combined':['EXPERIMENT_REGISTRY.json'],
      'rehabilitation_phase2d':['EXPERIMENT_REGISTRY.json'],
      'rehabilitation_phase2e':['metrics.json'],
      'rehabilitation_phase2f':['part_a_metrics.json','part_b_metrics.json'],
      'phase3b':['metrics.json','frequency_baselines.json'],
      'phase4':['metrics.json','protocol.json','protocol_digest.json','benchmark.csv'],
      'phase5':['metrics.json','protocol.json','protocol_digest.json','budget.json','benchmark.csv','demo.json','demo_budget.json','FINAL_RELEASE_SUMMARY.md']}
    for directory,files in reports.items():names.update('reports/'+directory+'/'+f for f in files)
    names.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'reports/phase5/screenshots').glob('*.png'))
    included=[]
    for name in sorted(names):
        source=ROOT/name;assert source.is_file(),name
        data=source.read_bytes()
        if source.suffix not in ('.png',):
            text=data.decode('utf-8');home=str(Path.home()).replace('\\','/').casefold()
            assert home not in text.replace('\\\\','\\').replace('\\','/').casefold(),'Private home path: '+name
            assert not re.search(r'gh[pousr]_[A-Za-z0-9]{20,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',text),'Credential material: '+name
        path=target/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        included.append({'path':name,'sha256':sha(path),'bytes':len(data)})
    scope='src/tests/test_contracts.py src/tests/test_environment_v2.py src/tests/test_control_and_execution.py src/tests/test_service_and_http.py src/tests/test_env.py src/tests/test_phase5.py src/tests/test_product_frontend.py'
    (target/'pytest.ini').write_text('[pytest]\ntestpaths = '+scope+'\npythonpath = .\naddopts = -p no:cacheprovider\n',encoding='utf-8')
    with (target/'README.md').open('a',encoding='utf-8') as stream:stream.write('\n### Sanitized candidate test scope\n\nDefault pytest in this candidate selects self-contained environment, contract, execution, HTTP, final-evidence and release-integration tests via pytest.ini. Historical research tests are preserved as source but require excluded private datasets/checkpoints/Git references; they are not represented as a passing full scientific suite here. No weights are downloaded automatically. Accepted PPO is visibly unavailable until matching authorized checkpoints/manifests are supplied locally.\n')
    for r in included:
        r['publication_sha256']=sha(target/r['path'])
        if r['sha256']!=r['publication_sha256']:r['adaptation']='Explicit sanitized release test-scope documentation'
    included.append({'path':'pytest.ini','publication_sha256':sha(target/'pytest.ini'),'adaptation':'Self-contained release runtime suite; historical tests require intentionally excluded artifacts'})
    licenses={}
    package=json.loads((ROOT/'frontend/package.json').read_text())
    for name in {**package['dependencies'],**package['devDependencies']}:
        entry=json.loads((ROOT/'frontend/node_modules'/name/'package.json').read_text());licenses[name]=entry.get('license','UNVERIFIED')
    assert all(v in ('MIT','ISC','Apache-2.0') for v in licenses.values()),licenses
    lock=json.loads((ROOT/'frontend/package-lock.json').read_text());lock_licenses={}
    for path,row in lock['packages'].items():
        if not path:continue
        license_name=row.get('license')
        if not license_name:
            text=(ROOT/'frontend'/path/'LICENSE').read_text()
            assert text.startswith('MIT License'),path
            license_name='MIT (verified installed LICENSE)'
        lock_licenses[license_name]=lock_licenses.get(license_name,0)+1
    manifest={'version':'phase5_sanitized_local_candidate','public_base_commit':BASE,
      'base_verification':'Existing publication/manifest.json in preserved release/phase2 records this exact public base; new branch must have only this parent ancestry plus the new snapshot commit.',
      'included':included,'frontend_direct_dependency_licenses':licenses,'frontend_lock_license_counts':lock_licenses,
      'excluded':['Private rehabilitation Git commits/history','Credentials and personal machine paths','node_modules and built dist','Virtual environments and browser caches','Raw training/evaluation datasets','All model checkpoints: redistribution rights not confirmed','Unnecessary generated logs/reports and historical snapshot archives'],
      'necessary_recording':'reports/phase5/demo.json is one canonical A* application recording, not a model or training dataset; it prevents additional demonstration executions.',
      'license_status':'No project-wide license invented; third-party notices retained. Confirm source/artifact redistribution rights before publication.',
      'publication_authorized':False}
    objects=subprocess.check_output(['git','rev-list','--objects',BASE],cwd=ROOT).decode().splitlines()
    manifest['inherited_public_artifacts']=[{'object':row.split(' ',1)[0],'path':row.split(' ',1)[1]} for row in objects if ' ' in row and row.lower().endswith(('.zip','.pt','.pth','.npz','.pkl'))]
    manifest['publication_blockers']=['Project-wide source/artifact redistribution rights require confirmation','Pre-existing public ancestry contains a legacy checkpoint. Candidate tree/new objects exclude weights, but full public history is not checkpoint-free; history was not rewritten.']
    (target/'RELEASE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'release_files':len(included)+1,'base':BASE,'checkpoint_copies':0,'frontend_licenses':'verified'}))
if __name__=='__main__':run()
