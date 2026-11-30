"""Verify publication-copy hashes, withheld payloads and immutable scientific inputs."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    manifest_path=ROOT/'publication/manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    expected=(ROOT/'publication/manifest.sha256').read_text().split()[0]
    assert digest(manifest_path)==expected,'Publication manifest checksum mismatch'
    for record in manifest['included']:
        path=(ROOT/record['path']).resolve()
        assert path.is_relative_to(ROOT) and path.is_file(),record['path']
        assert digest(path)==record['publication_sha256'],record['path']
    from src.scenarios import load_scenario,scenario_fingerprint
    count=withheld=0
    for folder,key in [('scenarios/v2','files'),('scenarios/phase2_v1','entries')]:
        base=ROOT/folder
        bank=json.loads((base/'manifest.json').read_text())
        for row in bank[key]:
            path=base/row['path']
            if row['role'] in {'final_test','final_id','distribution_shift'}:
                assert not path.exists(),str(path.relative_to(ROOT))
                assert any(e['path']==path.relative_to(ROOT).as_posix() and
                           e.get('scenario_fingerprint')==row['sha256'] for e in manifest['excluded'])
                withheld+=1
            else:
                assert scenario_fingerprint(load_scenario(path))==row['sha256']
                count+=1
    from src.rl.phase2.protocol import validate_protocol,AUTHORIZATION
    validate_protocol(ROOT/'reports/rehabilitation_phase2/protocol_v1.json',
        '0f53198170519155515789e5478af8ba2b0eb18aa554188afdd875816d3e5f91',AUTHORIZATION)
    for path in [ROOT/'README.md',ROOT/'reports/README.md',*sorted((ROOT/'publication').glob('*.md'))]:
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
            if not link.startswith(('https://','http://','#')):
                assert (path.parent/link).exists(),(path.relative_to(ROOT),link)
    # Raw outputs are deliberately outside the included inventory.
    assert not any(r['path'].endswith(('.zip','.pyc','.pdf','.npy')) for r in manifest['included'])
    summary={'included_hashes_verified':len(manifest['included']),
        'distributed_scenario_hashes_verified':count,'held_out_payloads_withheld':withheld,
        'frozen_protocol_and_source_hashes':'PASS','README_and_publication_links':'PASS','training_performed':False}
    print(json.dumps(summary,indent=2))
    return summary


if __name__=='__main__':verify()
