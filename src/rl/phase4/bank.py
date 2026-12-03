import numpy as np
from ...domain import Scenario,Task,DynamicEvent,ScenarioRole

GROUPS=[('primary',24,40,.08,(2,4)),('static',12,40,0.,(2,4)),('narrow',12,60,.08,(2,4)),
    ('temporary_blockage',12,60,.08,(2,4)),('high_activity',12,60,.25,(4,8)),('long_multitask',12,80,.08,(2,4))]

def make_case(index):
    if isinstance(index,bool) or not isinstance(index,(int,np.integer)) or not 0<=index<84:raise ValueError('Unknown Phase4 development scenario')
    offset=0
    for group,count,horizon,rate,life in GROUPS:
        if index<offset+count:break
        offset+=count
    else:raise ValueError('Unknown Phase4 development scenario')
    seed=14400000+index;rng=np.random.default_rng(seed);gap=int(rng.integers(6));row=int(rng.integers(1,3))
    walls=tuple((row,c) if index%2 else (c,row) for c in range(6) if c!=gap)
    if group in ('narrow','long_multitask'):walls=tuple((r,c) for r in (1,3) for c in range(6) if c!=(gap if r==1 else 5-gap))
    free=[(r,c) for r in range(6) for c in range(6) if (r,c) not in walls]
    robot,pickup,dropoff=[free[int(i)] for i in rng.choice(len(free),3,replace=False)]
    tasks=[Task('task0','item0',pickup,dropoff,3)]
    if group=='long_multitask':
        robot=(0,0);tasks=[Task('task0','item0',(5,5),(0,5),3),Task('task1','item1',(5,0),(0,0),2)]
    events=[]
    for step in range(1,horizon+1):
        if group=='temporary_blockage' and step==2:
            cell=(row,gap) if index%2 else (gap,row);events.append(DynamicEvent(step,cell,4))
        elif rng.random()<rate:events.append(DynamicEvent(step,free[int(rng.integers(len(free)))],int(rng.integers(life[0],life[1]+1))))
    scenario=Scenario(f'phase4-dev-v1-{group}-{seed}',(6,6),robot,walls,tuple(tasks),horizon,seed,tuple(events),'partial',ScenarioRole.VALIDATION,operating_mode='benchmark')
    return group,scenario
