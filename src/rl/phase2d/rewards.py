"""Optional obstacle-aware potential, computed only from public static occupancy."""
from collections import deque
from functools import lru_cache
import numpy as np
from ..combined.reward import MatchedReward

@lru_cache(maxsize=65536)
def static_distance(shape,walls,start,goal):
    queue=deque([(start,0)]);seen={start};blocked=set(walls)
    while queue:
        point,distance=queue.popleft()
        if point==goal:return distance
        for dr,dc in ((-1,0),(1,0),(0,-1),(0,1)):
            target=(point[0]+dr,point[1]+dc)
            if 0<=target[0]<shape[0] and 0<=target[1]<shape[1] and target not in blocked and target not in seen:
                seen.add(target);queue.append((target,distance+1))
    raise ValueError('Public static task graph is unreachable; shaping correctness failure')

def mission_potential(observation):
    grid=observation['grid'];shape=grid.shape[:2]
    robot=tuple(int(x) for x in np.argwhere(grid[:,:,3]>.5)[0])
    walls=tuple(tuple(int(x) for x in p) for p in np.argwhere(grid[:,:,0]>.5))
    scale=np.array([shape[0]-1,shape[1]-1]);remaining=0.
    for task in observation['tasks']:
        if task[7]>.5:continue
        pickup=tuple(int(x) for x in np.rint(task[:2]*scale));dropoff=tuple(int(x) for x in np.rint(task[2:4]*scale))
        if task[5]>.5:
            remaining+=static_distance(shape,walls,robot,pickup);robot=pickup
        remaining+=static_distance(shape,walls,robot,dropoff);robot=dropoff
    return -remaining

class Phase2DReward(MatchedReward):
    def __init__(self,env,obstacle_shaping=False,gamma=.99):
        super().__init__(env,False,gamma);self.obstacle_shaping=obstacle_shaping
    def step(self,action):
        if not self.obstacle_shaping:return super().step(action)
        before=self.previous
        obs,reward,terminated,truncated,info=self.env.step(action)
        boundary=terminated or truncated
        shaping=.1*(self.gamma*(0. if boundary else mission_potential(obs))-mission_potential(before))
        self.previous=obs
        return obs,reward+shaping,boundary,False,dict(info,external_reward=reward,original_truncated=truncated,shaping_reward=shaping)
