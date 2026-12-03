import numpy as np
import streamlit as st
from ..rl.phase3b import common as c
from ..rl.phase3b.study import model_for
from ..rl.phase3b.workspace import references,predict_case
from .world_model import render_observation
from .workspace import show_error

@st.cache_resource(show_spinner=False)
def model(seed,sha256):
    entry=next(r for r in c.read(c.OUT/'models.json') if r['seed']==seed and r['sha256']==sha256);return model_for(entry)

@st.cache_data(show_spinner=False)
def saved_cases():return references()

def panel():
    st.subheader('Structured temporal dynamics')
    st.caption('Known: movement, collisions, task transitions, reward and termination. Learned: exogenous visible occupancy births/removals from four partial observations. Actions affect mechanics, not the environmental-event network.')
    if not(c.OUT/'metrics.json').exists():st.info('The structured study has not produced validated prediction records yet.');return
    metrics=c.read(c.OUT/'metrics.json')
    if metrics['learned_environment_accepted']:st.success('Learned environmental-value gate passed on the recorded development bank.')
    else:st.warning('Learned environmental-value gate failed. Rule-derived accuracy and consistency do not establish neural learning success.')
    st.caption('Historical wm_public_v1 / Phase 3A failure status remains unchanged. Future random births are unobservable; probabilities are forecasts, not exact anticipation.')
    try:
        cases=saved_cases();case_id=st.selectbox('Recorded temporal case',list(range(len(cases))))
        method_label=st.selectbox('Environmental forecast',['Structured learned','Empirical age hazard','Empirical frequency','Public-rule persistence'])
        method={'Structured learned':'learned','Empirical age hazard':'age_hazard','Empirical frequency':'constant','Public-rule persistence':'persistence'}[method_label]
        seed=st.selectbox('Temporal model seed',[101,202,303]);entry=next(r for r in c.read(c.OUT/'models.json') if r['seed']==seed)
        horizon=st.selectbox('Prediction horizon',[1,3,5,10],index=3)
        rates=c.read(c.OUT/'frequency_baselines.json');case=cases[case_id];result=predict_case(case,method,rates,model(seed,entry['sha256']) if method=='learned' else None,horizon)
    except Exception as error:show_error(error);return
    predicted=result['predicted_grids'][-1];predctx=result['predicted_contexts'][-1];actual=np.asarray(case['reference_grids'][horizon-1]);initial=case['initial'].observation();observed=initial['grid'];actualctx=case['states'][horizon-1].observation()['context'];prob=result['probabilities'][-1]
    st.caption(f"Contract public_transition_v2 | model {entry['sha256'][:16]} | {entry['parameters']:,} parameters | forecast {result['elapsed_ms']:.3f} ms | 0 new simulator transitions")
    a,b,d=st.columns(3)
    with a:st.markdown(render_observation(observed,'OBSERVED INITIAL HISTORY END',carrying=initial['context'][0]>.5,complete=initial['context'][1]>.5),unsafe_allow_html=True)
    with b:st.markdown(render_observation(predicted,'PREDICTED - UNEXECUTED',predicted=True,carrying=predctx[0]>.5,complete=predctx[1]>.5),unsafe_allow_html=True)
    with d:st.markdown(render_observation(actual,'RECORDED REFERENCE',carrying=actualctx[0]>.5,complete=actualctx[1]>.5),unsafe_allow_html=True)
    previous=observed if horizon==1 else result['predicted_grids'][-2];empty=(previous[:,:,0]<.5)&(previous[:,:,1]<.5);occupied=previous[:,:,1]>.5
    st.write({'Predetermined actions':case['actions'][:horizon],'Visible birth probability sum (last forecast)':round(float(prob[:,:,0][empty].sum()),4),
        'No hidden future schedules or simulator corrections':True,'Rule-derived outcomes under forecast occupancy':result['events'][-1]})
    st.caption('Point trajectories use fixed 0.5 residual thresholds. Recorded aggregate uncertainty metrics use 16 sampled particles; a point forecast is not a calibrated distribution.')
    with st.expander('Occupancy-change probability maps'):
        st.write('Visible birth probabilities on currently empty free cells');st.dataframe(np.where(empty,prob[:,:,0],np.nan),hide_index=True)
        st.write('Removal probabilities on currently occupied cells');st.dataframe(np.where(occupied,prob[:,:,1],np.nan),hide_index=True)
    points=lambda grids:[tuple(map(int,np.argwhere(np.asarray(g)[:,:,3]>.5)[0])) for g in grids]
    st.dataframe([{'Step':i+1,'Predicted robot':str(p),'Recorded robot':str(q)} for i,(p,q) in enumerate(zip(points(result['predicted_grids']),points(case['reference_grids'][:horizon])))],use_container_width=True,hide_index=True)
    st.subheader('Recorded prediction errors by horizon')
    key='learned_'+str(seed) if method=='learned' else method
    st.dataframe([{'Horizon':h,**v} for h,v in metrics['multistep'][key].items()],use_container_width=True,hide_index=True)
    path=c.OUT/'planning.json'
    if path.exists():
        planning=c.read(path);st.subheader('Predictive planning reference')
        st.write({'Learned MPC':planning.get('learned_mpc',planning.get('status')),'Public-rule MPC':planning.get('public_rule_mpc','Not executed')})
        examples=c.RAW/'ui_planning.json'
        if examples.exists():
            recorded=c.read(examples)
            if recorded:
                first=recorded[0];st.caption(f"Recorded {first['controller']} candidate sequences and first executed actions; no live planning or execution here.")
                st.dataframe(first['first_plans'][0]['top_candidates'],use_container_width=True,hide_index=True)
                st.write({'Selected first action':first['first_plans'][0]['selected_action'],'Recorded robot positions':first['actual_positions']})
