"""Read-only predictions paired with saved, authorized counterfactual references."""
import time
import numpy as np
from . import common as c
from .model import predict,EVENTS,DELTAS
from .world import load_model,load_data

class WorldWorkspace:
    def catalog(self):
        path=c.OUT/'world_checkpoints.json'
        return c.read(path) if path.is_file() else []
    def data(self,condition):
        if condition not in ('evaluation','partial_evaluation'):raise ValueError('Only recorded world-model evaluation conditions are available')
        return load_data(condition)
    def comparison(self,entry,data,group_id,action,model=None):
        if isinstance(group_id,bool) or not isinstance(group_id,(int,np.integer)) or group_id<0:raise ValueError('Invalid recorded group')
        if isinstance(action,bool) or action not in range(5):raise ValueError('Invalid candidate action')
        indices=np.flatnonzero(data['group_id']==group_id)
        matches=[i for i in indices if data['action'][i]==action]
        if len(indices)!=5 or len(matches)!=1:raise ValueError('Counterfactual reference group is incomplete')
        i=matches[0];model=model or load_model(entry);start=time.perf_counter()
        output=predict(model,data['grid'][i],data['context'][i],action);latency=(time.perf_counter()-start)*1000
        current=tuple(map(int,np.argwhere(data['grid'][i,:,:,3]>.5)[0]));actual=tuple(map(int,np.argwhere(data['next_grid'][i,:,:,3]>.5)[0]))
        dr,dc=DELTAS[int(output['motion'][0])];position=(current[0]+dr,current[1]+dc)
        truth=data['events'][i].astype(bool);guessed=output['events'][0];occ=output['occupancy'][0].reshape(6,6);actual_occ=data['occupancy'][i].astype(bool).reshape(6,6)
        union=np.logical_or(occ,actual_occ).sum()
        return {'observed_grid':data['grid'][i],'actual_grid':data['next_grid'][i],'predicted_position':position,'observed_position':current,
            'observed_carrying':bool(data['context'][i,0]>.5),'observed_complete':bool(data['context'][i,1]>.5),
            'actual_position':actual,'predicted_dynamic':occ,'predicted_events':dict(zip(EVENTS,map(bool,guessed))),
            'event_probabilities':dict(zip(EVENTS,map(float,output['event_probabilities'][0]))),'actual_events':dict(zip(EVENTS,map(bool,truth))),
            'predicted_reward':float(output['reward'][0]),'actual_reward':float(data['reward'][i]),'reward_absolute_error':abs(float(output['reward'][0])-float(data['reward'][i])),
            'position_correct':position==actual,'dynamic_iou':float(np.logical_and(occ,actual_occ).sum()/union) if union else 1.,
            'inference_ms':latency,'checkpoint_sha256':entry['sha256'],'candidate_action':int(action),'new_simulator_transitions':0,
            'reference':'Recorded canonical simulator transition, no live execution','multistep_supported':False}
