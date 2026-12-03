"""Accepted-policy configuration; failed policies remain diagnostic replay only."""
import time
import streamlit as st
from .workspace import render_replay,show_error,remember

def panel(render_grid):
    from ..rl.combined.application import CurriculumService
    service=CurriculumService()
    try:catalog=service.catalog()
    except Exception as error:show_error(error);return
    st.subheader('Accepted curriculum policies')
    st.caption('Development-validation playback. Stage 1 begins carrying an item. Policy stage, observation and initialization must match.')
    if not catalog:st.info('No accepted learned-policy metadata is available.');return
    labels={f"Stage {p['stage']} | seed {p['training_seed']} | {p['experiment']} | {p['checkpoint_sha256'][:12]}":p for p in catalog}
    label=st.selectbox('Accepted policy',list(labels));policy=labels[label]
    st.caption(f"Stage {policy['stage']} · {policy['research_scope']} · Checkpoint {policy['checkpoint_sha256'][:12]} · Fallback disabled")
    with st.expander('Policy contract'):
        st.write({'stage':policy['stage'],'observation_schema':policy['observation_schema'],'available':policy['available']})
        st.code(policy['checkpoint_sha256'],language=None)
    scenarios=service.scenarios(policy['stage']);seeds={s.scenario_id:s.seed for s in scenarios}
    identity=st.selectbox('Frozen development scenario',list(seeds))
    controller=st.radio('Execution controller',['Learned PPO','Classical A*'],horizontal=True)
    if not policy['available']:st.warning('The accepted checkpoint is not available on this machine.')
    if st.button('Run accepted research policy',type='primary',disabled=not policy['available']):
        try:
            started=time.perf_counter()
            with st.spinner('Loading compatible controller and executing mission…'):
                payload=service.run(stage=policy['stage'],training_seed=policy['training_seed'],
                    scenario_seed=seeds[identity],controller='ppo' if controller=='Learned PPO' else 'astar')
            st.session_state['curriculum_result']=payload;st.session_state.pop('curriculum_identity',None)
            st.session_state['curriculum_latency_ms']=1000*(time.perf_counter()-started);remember(payload['episode_result'])
        except Exception as error:show_error(error)
    if 'curriculum_result' not in st.session_state:return
    payload=st.session_state['curriculum_result'];result=payload['episode_result']
    st.subheader('Confirmed backend result')
    st.write({'mode':payload['mode'],'success':result['success'],'termination':result['termination_reason']})
    st.caption(f"Measured model-loading plus mission/serialization latency: {st.session_state.get('curriculum_latency_ms',0):.1f} ms. Not an embedded-device benchmark.")
    render_replay(result,key='curriculum')
