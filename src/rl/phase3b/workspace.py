"""Read-only structured forecasts from saved public initial histories."""
import pickle,time
import numpy as np
from . import common as c
from .study import model_for
from .evaluate import forecast

def references():
    row=next(r for r in c.read(c.OUT/'budget.json')['tasks'] if r['name']=='rollout_references')
    assert row['status']=='complete' and c.sha256(c.ROOT/row['path'])==row['sha256']
    with (c.ROOT/row['path']).open('rb') as stream:return pickle.load(stream) # owned, SHA-bound local research artifact

def predict_case(case,method,rates,model=None,horizon=10):
    if horizon not in (1,3,5,10):raise ValueError('Unsupported forecast horizon')
    state=case['initial'];history=case['history'].copy();valid=case['valid'].copy();predicted=[];contexts=[];probabilities=[];events=[];start=time.perf_counter()
    for action in case['actions'][:horizon]:
        state,out,history,valid,prob=forecast(state,action,history,valid,method,rates,model)
        predicted.append(state.observation()['grid']);contexts.append(state.observation()['context']);probabilities.append(prob);events.append({k:out[k] for k in ('reward','collision','pickup','delivery','terminated','timeout')})
    return {'predicted_grids':predicted,'predicted_contexts':contexts,'probabilities':probabilities,'events':events,'elapsed_ms':(time.perf_counter()-start)*1000,
        'new_simulator_transitions':0,'history_feedback':'Predicted states only after initialization','method':method}
