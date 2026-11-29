"""Final reports-only output manifest and source/result preservation check."""
from pathlib import Path
import hashlib,json,subprocess
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'reports';E=R/'evidence'
before=json.loads((E/'preservation_before.json').read_text())
changed=[p for p,v in before.items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=v['sha256']]
status=subprocess.check_output(['git','status','--short','--untracked-files=all'],cwd=ROOT).decode()
(E/'final_git_status.txt').write_text(status,encoding='utf-8')
nonreport=[line for line in status.splitlines() if line and not line[3:].replace('\\','/').startswith('reports/')]
diff=subprocess.run(['git','diff','--exit-code'],cwd=ROOT,capture_output=True,text=True)
assert not changed and not nonreport and diff.returncode==0
manifest=[]
for p in sorted(R.rglob('*')):
    if p.is_file():manifest.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size))
(E/'generated_files.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
deliverables=[p for p in R.iterdir() if p.suffix in ['.md','.pdf']]
result=dict(protected_original_files=len(before),changed_original_files=changed,tracked_diff_exit=diff.returncode,
    nonreport_changes=nonreport,markdown_chapters=len(list(R.glob('[0-1][0-9]_*.md'))),
    generated_files=len(manifest),primary_deliverables={p.name:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(deliverables)})
(E/'final_preservation_and_deliverables.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
