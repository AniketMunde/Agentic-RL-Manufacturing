"""Hash-bound authorization and conservative cross-run collected-transition accounting."""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
from uuid import uuid4
from ...domain import integer

ROOT = Path(__file__).resolve().parents[3]
AUTHORIZATION = 'PHASE2_CPU_PILOT_2026_11_29'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hash(path):
    # Portable text hash; scientific evidence itself uses exact byte hashes.
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def validate_protocol(path, expected_hash, authorization):
    if authorization != AUTHORIZATION:
        raise PermissionError('Explicit Phase 2 authorization/configuration is required')
    path = Path(path)
    if sha256(path) != expected_hash:
        raise PermissionError('Frozen protocol SHA-256 does not match')
    protocol = json.loads(path.read_text(encoding='utf-8'))
    if protocol['authorization'] != AUTHORIZATION or protocol['phase'] != 2:
        raise PermissionError('Protocol is not authorized for Phase 2')
    if protocol['max_collected_timesteps'] != 200_000 or protocol['training_seeds'] != [101,202,303]:
        raise PermissionError('Pilot budget/seeds differ from the authorized frozen plan')
    if protocol['ppo']['n_envs'] != 4 or protocol['ppo']['n_steps'] != 128:
        raise PermissionError('Rollout granularity differs from the frozen plan')
    if protocol['stage_budgets'] != {'1':24576,'2':40960} or protocol['reward_variant'] != 'reward_v1':
        raise PermissionError('Unapproved training stage, budget or reward variant')
    if sha256(ROOT/protocol['bank_manifest']) != protocol['bank_manifest_sha256']:
        raise PermissionError('Frozen bank manifest changed')
    for name, digest in protocol['source_hashes'].items():
        if source_hash(ROOT/name) != digest:
            raise PermissionError(f'Frozen training source changed: {name}')
    return protocol


class BudgetLedger:
    def __init__(self, directory, protocol_hash, maximum=200_000):
        integer(maximum,'maximum',1)
        self.path = Path(directory)/'budget_ledger.json'
        self.lock = self.path.with_suffix('.lock')
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.maximum, self.protocol_hash = maximum, protocol_hash
        if not self.path.exists():
            with self.path.open('x',encoding='utf-8') as stream:
                json.dump({'protocol_sha256':protocol_hash,'maximum':maximum,'runs':[]},stream,indent=2)
        data = self.read()
        if data['protocol_sha256'] != protocol_hash or data['maximum'] != maximum:
            raise PermissionError('Ledger belongs to a different protocol')

    def read(self):
        return json.loads(self.path.read_text(encoding='utf-8'))

    @contextmanager
    def locked(self):
        handle=self.lock.open('x',encoding='utf-8')
        try:
            yield
        finally:
            handle.close()  # Windows cannot unlink an open file.
            self.lock.unlink()

    def write(self, data):
        temp = self.path.with_name('ledger_'+uuid4().hex+'.tmp')
        temp.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
        temp.replace(self.path)

    def reserve(self, *, stage, seed, transitions, stage1_passed=False):
        integer(transitions,'transitions',1)
        if stage not in {1,2} or seed not in {101,202,303}:
            raise PermissionError('Training is authorized only for stages 1-2 and the three frozen seeds')
        if stage == 2 and not stage1_passed:
            raise PermissionError('Stage 1 threshold has not passed')
        maximum = 24576 if stage == 1 else 40960
        if transitions > maximum or transitions % 512:
            raise PermissionError('Requested transitions exceed the stage budget or rollout granularity')
        with self.locked():
            data = self.read()
            if any(r['stage']==stage and r['seed']==seed for r in data['runs']):
                raise PermissionError('A stage/seed run already exists; automatic retries are forbidden')
            charged = sum(r.get('actual_collected',r['reserved']) for r in data['runs'])
            if charged + transitions > self.maximum:
                raise PermissionError('Overall collected-transition budget would be exceeded')
            run_id = uuid4().hex
            data['runs'].append({'run_id':run_id,'stage':stage,'seed':seed,'reserved':transitions,'status':'reserved'})
            self.write(data)
            return run_id

    def finish(self, run_id, actual):
        integer(actual,'actual collected')
        with self.locked():
            data = self.read()
            record = next(r for r in data['runs'] if r['run_id']==run_id)
            if record['status'] != 'reserved' or actual > record['reserved']:
                raise PermissionError('Invalid completion or budget overrun')
            record.update(actual_collected=actual,status='completed')
            self.write(data)


def checkpoint_compatible(manifest, env):
    return (manifest.get('curriculum_stage') == env.stage
            and manifest.get('environment_version') == 'manufacturing_v2_curriculum_finite_v1'
            and manifest.get('observation_contract') == json.loads(json.dumps(env.observation_contract())))
