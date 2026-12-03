"""Separate development bank with complete original training-support overlap audit."""
from functools import lru_cache
import hashlib,json
import numpy as np
from ...domain import Scenario,Task,ScenarioRole
from ...scenarios import load_scenario,scenario_fingerprint
from ..phase2.protocol import ROOT,sha256
from ..combined.control import read

@lru_cache(maxsize=32)
def transforms(n):
    maps=[]
    for reflected in (False,True):
        for turns in range(4):
            mapping={}
            for row in range(n):
                for col in range(n):
                    a,b=row,(n-1-col if reflected else col)
                    for _ in range(turns):a,b=b,n-1-a
                    mapping[(row,col)]=(a,b)
            maps.append(mapping)
    return maps

@lru_cache(maxsize=4096)
def transformed_walls(walls,n):
    return tuple(tuple(sorted(m[p] for p in walls)) for m in transforms(n))

def symmetry_key(scenario):
    n=scenario.grid_shape[0]
    if scenario.grid_shape!=(n,n):raise ValueError('D4 audit requires square grids')
    walls=transformed_walls(tuple(sorted(scenario.static_obstacles)),n)
    candidates=[]
    for index,mapping in enumerate(transforms(n)):
        candidates.append((n,scenario.max_steps,mapping[scenario.initial_robot],walls[index],
            tuple((mapping[t.pickup],mapping[t.dropoff],t.priority) for t in scenario.tasks),
            tuple((e.step,mapping[e.cell],e.lifetime) for e in scenario.dynamic_events)))
    return hashlib.sha256(repr(min(candidates)).encode()).hexdigest()

def horizontal_development(index):
    seed=7_300_000+index;rng=np.random.default_rng(seed)
    row=int(rng.integers(1,3));gap=int(rng.integers(6))
    walls=tuple((row,c) for c in range(6) if c!=gap)
    free=[(r,c) for r in range(6) for c in range(6) if (r,c) not in walls]
    robot,pickup,dropoff=(free[int(i)] for i in rng.choice(len(free),3,replace=False))
    return Scenario(f'phase2d-s3-id-{seed}',(6,6),robot,walls,
        (Task('task-0','item-0',pickup,dropoff,3),),60,seed,role=ScenarioRole.VALIDATION,operating_mode='benchmark')

def load_family(family,stage=3):
    if stage in (4,5):
        if family not in ('cross','debug'):raise ValueError('Unknown later-stage family')
        from ..phase2.evaluation import load_bank
        return load_bank(ROOT/'scenarios/phase2_v1',stage,'validation' if family=='cross' else 'debugging')
    if family not in ('id','cross','debug'):raise PermissionError('Only Phase2D development families are permitted')
    manifest=read(ROOT/'scenarios/phase2d_v1/manifest.json');scenarios=[]
    for row in manifest['entries']:
        if row['family']!=family:continue
        path=ROOT/row['path']
        if sha256(path)!=row['file_sha256']:raise PermissionError('Serialized scenario bytes changed')
        scenario=load_scenario(path)
        if scenario.role==ScenarioRole.FINAL_TEST or scenario_fingerprint(scenario)!=row['scenario_sha256']:
            raise PermissionError('Scenario role/hash mismatch')
        if scenario.seed!=row['seed']:raise PermissionError('Scenario seed mismatch')
        scenarios.append(scenario)
    return scenarios
