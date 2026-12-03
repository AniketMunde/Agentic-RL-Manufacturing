"""Session-local recorded trajectory playback. Never calls an environment step."""
from dataclasses import dataclass
import time

@dataclass
class Playback:
    cursor:int=0
    playing:bool=False
    last_tick:float=0.
    generation:int=0
    def apply(self,event,length,now=None):
        now=time.monotonic() if now is None else now
        if event=='resume':self.playing=self.cursor<length;self.last_tick=now
        elif event=='pause':self.playing=False
        elif event=='step':self.cursor=min(length,self.cursor+1);self.playing=False
        elif event=='reset':self.cursor=0;self.playing=False;self.generation+=1
        elif event=='stop':self.playing=False
        else:raise ValueError('Unknown playback event')
    def tick(self,length,interval,now=None):
        now=time.monotonic() if now is None else now
        if self.playing and now-self.last_tick>=interval:
            self.cursor=min(length,self.cursor+1);self.last_tick=now
            if self.cursor==length:self.playing=False
        return self.cursor

def state_for(result,cursor):
    from ..domain import EnvironmentState
    trajectory=result['trajectory']
    if not 0<=cursor<=len(trajectory):raise ValueError('Replay frame outside trajectory')
    data=trajectory[cursor-1]['state_after'] if cursor else trajectory[0]['state_before'] if trajectory else result['final_state']
    return EnvironmentState.from_dict(data)
