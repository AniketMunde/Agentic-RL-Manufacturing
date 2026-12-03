"""Industrial research workspace; canonical services execute, recorded data renders."""
from pathlib import Path
import sys
import streamlit as st
PROJECT_ROOT=Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:sys.path.insert(0,str(PROJECT_ROOT))
from src.service import ExecutionService
from src.domain import jsonable
from src.dashboard.visuals import render_state_svg
from src.dashboard.workspace import render_replay,show_error,remember

DEFAULT_COMMAND='Move item A from Storage A to Assembly B'

def render_grid_html(state):
    """Legacy renderer entry point retained; SVG preserves overlapping markers."""
    return render_state_svg(state)

def task_table(state):return [jsonable(t) for t in state.tasks]

def run_live_episode(use_rl=False,max_steps=200,speed=0.,*,command=DEFAULT_COMMAND,seed=0,
                     allow_fallback=False,service=None,on_step=None):
    """Compatibility name: complete canonical mission; UI labels its later replay."""
    service=service or ExecutionService()
    return service.run_command(command,controller='ppo' if use_rl else 'astar',seed=seed,
        max_steps=max_steps,allow_fallback=allow_fallback,on_step=on_step)

def main():
    from src.dashboard.theme import apply,navigation
    from src.dashboard import workspace,research
    st.set_page_config(page_title='Manufacturing | Research operations',layout='wide',initial_sidebar_state='expanded')
    apply();page=navigation()
    from src.dashboard import operations
    if page=='Overview':operations.overview();return
    if page=='Model Evaluation':operations.evaluation();return
    if page=='Predictive Planning':operations.predictive();return
    if page=='Diagnostics':operations.diagnostics();return
    mission_view=st.radio('Mission view',['Execute mission','Recorded replay'],horizontal=True)
    if mission_view=='Recorded replay':
        st.header('Simulation · trajectory playback')
        result=st.session_state.get('phase4_result',{}).get('episode_result') or st.session_state.get('curriculum_result',{}).get('episode_result') or st.session_state.get('configured_result') or st.session_state.get('last_result',{}).get('episode_result')
        if result:render_replay(result,key='simulation')
        else:st.info('Configure and start a mission in Mission control. Its confirmed backend trajectory will be available here.')
        return
    st.header('Manufacturing mission control')
    st.caption('Canonical robot-task simulation · development scenarios · explicit controller provenance')
    mode=st.selectbox('Workspace',['Command simulation','Accepted curriculum replay','Configured benchmark','Planning benchmark mission'])
    if mode=='Planning benchmark mission':operations.mission();return
    if mode=='Accepted curriculum replay':
        from src.dashboard.curriculum import panel
        panel(render_grid_html);return
    try:service=ExecutionService()
    except Exception as error:show_error(error);return
    if mode=='Configured benchmark':workspace.configured_scenario(service);return
    command=st.text_input('Natural Language Task',DEFAULT_COMMAND)
    try:plan=service.plan(command)
    except ValueError as error:show_error(error);return
    with st.expander('Resolved mission plan',expanded=True):
        st.dataframe([jsonable(task) for task in plan.tasks],use_container_width=True,hide_index=True)
    one,two,three=st.columns(3)
    with one:
        st.caption('Operational command controller: Classical A*. Stage3 neural navigation remains unaccepted.')
        with st.expander('Legacy checkpoint compatibility diagnostic'):
            use_rl=st.checkbox('Test historical PPO compatibility',value=False)
            allow_fallback=st.checkbox('Allow reported A* fallback',value=False)
            st.caption('Diagnostic only. Failed checkpoints are not accepted operational policies. Compatible Stage1/2 profiles are in Accepted curriculum replay.')
    with two:
        max_steps=st.slider('Max Steps',10,300,200)
        seed=st.number_input('Scenario seed',min_value=0,max_value=2**31-1,value=0,step=1)
    with three:
        speed=st.slider('Animation Speed',0.,1.,.5)
        st.caption('Playback only. Scientific outcomes do not depend on speed.')
        st.session_state['display_playback_speed']=speed
    if st.button('Start mission',type='primary'):
        try:
            import time
            started=time.perf_counter()
            with st.spinner('Executing canonical mission…'):
                outcome=run_live_episode(use_rl,max_steps,speed,command=command,seed=seed,
                    allow_fallback=allow_fallback,service=service)
            st.session_state['last_result']=outcome
            st.session_state['last_mission_latency_ms']=1000*(time.perf_counter()-started)
            st.session_state.pop('mission_identity',None);remember(outcome['episode_result'])
        except Exception as error:show_error(error)
    if 'last_result' in st.session_state:
        result=st.session_state['last_result']['episode_result']
        st.subheader('Confirmed mission result')
        if result['success']:st.success('Mission completed by the reported effective controller.')
        else:st.warning('Mission did not complete. The full failure trajectory and costs are retained.')
        st.caption(f"Measured execution and result preparation: {st.session_state.get('last_mission_latency_ms',0):.1f} ms; playback excluded.")
        render_replay(result,key='mission')

if __name__=='__main__':main()
