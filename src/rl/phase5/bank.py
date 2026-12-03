import hashlib
import numpy as np
from ...domain import Scenario,Task,DynamicEvent,ScenarioRole
from ..phase2d.banks import transforms

GROUPS=('primary','narrow','activity_shift','multitask')
def geometry(s):
    n=s.grid_shape[0]
    values=[(n,m[s.initial_robot],tuple(sorted(m[p] for p in s.static_obstacles)),tuple((m[t.pickup],m[t.dropoff],t.priority) for t in s.tasks)) for m in transforms(n)]
    return hashlib.sha256(repr(min(values)).encode()).hexdigest()

def candidate(index,group):
    seed=25500000+index;rng=np.random.default_rng(seed);gap=int(rng.integers(6));row=int(rng.integers(1,3))
    walls=tuple((row,c) if index%2 else (c,row) for c in range(6) if c!=gap)
    if group in ('narrow','multitask'):walls=tuple((r,c) for r in (1,3) for c in range(6) if c!=(gap if r==1 else 5-gap))
    free=[(r,c) for r in range(6) for c in range(6) if (r,c) not in walls]
    cells=[free[int(i)] for i in rng.choice(len(free),5 if group=='multitask' else 3,replace=False)]
    tasks=[Task('t0','material0',cells[1],cells[2],3)]
    if group=='multitask':tasks.append(Task('t1','material1',cells[3],cells[4],2))
    horizon=40 if group=='primary' else 80 if group=='multitask' else 60
    rate,life=(.25,(4,8)) if group=='activity_shift' else (.08,(2,4))
    events=tuple(DynamicEvent(t,free[int(rng.integers(len(free)))],int(rng.integers(life[0],life[1]+1))) for t in range(1,horizon+1) if rng.random()<rate)
    return Scenario(f'phase5-final-{group}-{seed}',(6,6),cells[0],walls,tuple(tasks),horizon,seed,events,'partial',ScenarioRole.FINAL_TEST,operating_mode='benchmark')
