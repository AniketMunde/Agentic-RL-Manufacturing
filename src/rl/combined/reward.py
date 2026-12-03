"""Raw public-coordinate potential; original finite mission boundary semantics."""
import gymnasium as gym
import numpy as np

def active_potential(obs):
    grid=obs['grid']
    robot=np.argwhere(grid[:,:,3]>.5)
    goal=np.argwhere(grid[:,:,6]>.5)
    if len(robot)!=1 or len(goal)!=1:raise ValueError('Expected one public robot and active goal')
    return -float(np.abs(robot[0]-goal[0]).sum())

def bonus(before,after,gamma=.99,coefficient=.1,boundary=False):
    if not 0<=gamma<1 or coefficient<0:raise ValueError('Invalid shaping configuration')
    return coefficient*(gamma*(0. if boundary else active_potential(after))-active_potential(before))

class MatchedReward(gym.Wrapper):
    def __init__(self,env,shaping=False,gamma=.99):
        super().__init__(env)
        self.shaping,self.gamma,self.previous=shaping,gamma,None
    def reset(self,**kwargs):
        self.previous,info=self.env.reset(**kwargs)
        return self.previous,info
    def step(self,action):
        obs,reward,terminated,truncated,info=self.env.step(action)
        shaping=bonus(self.previous,obs,self.gamma,boundary=terminated or truncated) if self.shaping else 0.
        self.previous=obs
        info=dict(info,external_reward=reward,original_truncated=truncated,shaping_reward=shaping)
        return obs,reward+shaping,terminated or truncated,False,info
