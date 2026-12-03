"""Professional session/replay components backed exclusively by canonical records."""
import html,json,logging,re,time
from pathlib import Path
from types import SimpleNamespace
import streamlit as st
from ..domain import ControllerAction,EnvironmentState,jsonable
from ..rl.phase2.protocol import ROOT
from .playback import Playback,state_for
from .visuals import render_state_svg,legend

def show_error(error):
    logger=logging.getLogger('manufacturing.ui')
    directory=ROOT/'runs/phase2d';directory.mkdir(parents=True,exist_ok=True)
    if not logger.handlers:logger.addHandler(logging.FileHandler(directory/'ui_diagnostics.log',encoding='utf-8'))
    logger.error('UI operation failed',exc_info=(type(error),error,error.__traceback__))
    text=str(error) if isinstance(error,ValueError) else 'The operation could not be completed. Review the local diagnostic log.'
    text=re.sub(r'[A-Za-z]:[\\/][^\s\"\']+','[local resource]',text)
    text=re.sub(r'/Users/[^\s]+','[local resource]',text)
    st.error(text[:350])

def typed_records(records):
    return [SimpleNamespace(action=ControllerAction(r['action']),collision=r['collision'],
        state_before=EnvironmentState.from_dict(r['state_before']),state_after=EnvironmentState.from_dict(r['state_after'])) for r in records]

def render_replay(result,*,key='mission'):
    trajectory=result.get('trajectory',[]);length=len(trajectory);storage=key+'_playback'
    identity=(result['mission_id'],result['controller'].get('checkpoint_identity'),length,result['reward'])
    if st.session_state.get(key+'_identity')!=identity:
        st.session_state[storage]=Playback(cursor=length);st.session_state[key+'_identity']=identity
    playback=st.session_state[storage]
    speed=st.session_state.get('display_playback_speed',.5)
    fragment=st.experimental_fragment
    @fragment(run_every=.25 if playback.playing else None)
    def display():
        current=st.session_state[storage];before=current.cursor
        current.tick(length,max(.1,1.1-speed))
        controls=st.columns(5)
        for column,event,label in zip(controls,['pause','resume','step','reset','stop'],['Pause playback','Resume playback','Single step','Reset replay','Stop playback']):
            with column:
                disabled=not length or (event in ('resume','step') and current.cursor>=length)
                if st.button(label,key=key+'_'+event,disabled=disabled):
                    current.apply(event,length);st.rerun()
        slider_key=key+'_frame_'+str(current.generation)
        if current.playing or current.cursor!=before:st.session_state[slider_key]=current.cursor
        if length:
            current.cursor=st.slider('Replay step',0,length,current.cursor,key=slider_key)
        else:st.info('No action trajectory was recorded; displaying the backend final state.')
        state=state_for(result,current.cursor);visible=trajectory[:current.cursor]
        record=visible[-1] if visible else None;metadata=result['controller'];configuration=metadata['configuration']
        effective=record['controller'] if record else trajectory[0]['controller'] if trajectory else metadata['effective_controller']
        metrics=st.columns(4)
        metrics[0].metric('Execution step',state.step_count)
        metrics[1].metric('External reward',f"{record['cumulative_reward'] if record else 0.:.2f}")
        metrics[2].metric('Collision attempts',record['cumulative_collisions'] if record else 0)
        metrics[3].metric('Completed tasks',f'{state.current_task_index}/{len(state.tasks)}')
        canvas,inspector=st.columns([2.25,1])
        with canvas:
            st.markdown(render_state_svg(state,records=typed_records(visible),
                coordinates=st.session_state.get('display_coordinates',True),
                executed_path=st.session_state.get('display_executed_path',True)),unsafe_allow_html=True)
            st.caption(legend())
            st.caption('Recorded trajectory playback. Backend computation completed before playback; speed and controls never change mission outcomes.')
        with inspector:
            st.subheader('Mission inspector')
            active=state.tasks[state.current_task_index] if state.current_task_index<len(state.tasks) else None
            fields=[('Robot',state.robot_pos),('Active goal',(active.dropoff if active.status=='picked' else active.pickup) if active else 'Complete'),
                ('Task',active.task_id if active else 'Complete'),('Priority',active.priority if active else '—'),
                ('Carrying','Yes' if active and active.status=='picked' else 'No'),
                ('Current action',ControllerAction(record['action']).name if record else 'Not started'),
                ('Remaining steps',(state.execution_budget or state.max_steps)-state.step_count),
                ('Requested',metadata['requested_controller']),('Effective',effective),
                ('Fallback','Yes' if metadata['requested_controller']!=effective else 'No'),
                ('Recoveries',sum(r['recovery'] is not None for r in visible)),
                ('Status',result['termination_reason'] if current.cursor==length else 'Recorded playback')]
            pairs=''.join('<dt style="color:#6b798b">'+html.escape(label)+'</dt><dd style="margin:0;font-weight:500">'+html.escape(str(value))+'</dd>' for label,value in fields)
            st.markdown('<div style="background:white;border:1px solid #dce3e9;border-radius:4px;padding:12px;font-size:13px"><dl style="display:grid;grid-template-columns:110px auto;gap:7px;margin:0">'+pairs+'</dl></div>',unsafe_allow_html=True)
            with st.expander('Controller and mission provenance'):
                st.caption('Mission');st.code(result['mission_id'],language=None)
                st.caption('Scenario');st.code(result['scenario_id'],language=None)
                st.write({'stage':configuration.get('curriculum_stage'),'observation_schema':metadata['observation_schema'],
                    'reward_contract':result['reward_version']})
                st.caption('Checkpoint identity');st.code(metadata.get('checkpoint_identity') or 'Classical controller',language=None)
            if metadata['effective_controller']=='ppo':st.caption('Action probabilities and critic values were not recorded in this mission. No reasoning trace is inferred.')
            st.caption('Controller-provided planned route is unavailable in this record; PPO shows executed history only.')
        st.subheader('Task sequence')
        st.dataframe([jsonable(t) for t in state.tasks],use_container_width=True,hide_index=True)
        st.subheader('Execution event log')
        st.dataframe([{'step':r['step'],'action':ControllerAction(r['action']).name,'controller':r['controller'],
            'position':r['state_after']['robot_pos'],'external reward':r['reward'],'collision':r['collision'],
            'recovery':r['recovery']['reason'] if r['recovery'] else None} for r in visible[-15:]],use_container_width=True,hide_index=True)
    display()

def overview():
    from .research import experiment_rows,load_json
    from ..rl.combined.application import CurriculumService
    st.header('Research operations overview')
    st.markdown('<div class="research-band">Local industrial robotics simulation. Recorded development-validation results; no production certification or physical robot control.</div>',unsafe_allow_html=True)
    catalog=CurriculumService().catalog();state=load_json('reports/rehabilitation_phase2d/EXECUTION_STATE.json',{})
    metrics=st.columns(3);metrics[0].metric('Recorded accepted profiles',len(catalog));metrics[1].metric('Phase 2D learning interactions',state.get('new_collected',0))
    families={'astar'}
    if any(p['available'] for p in catalog):families.add('ppo')
    metrics[2].metric('Available mission controller families',len(families))
    st.caption('In-process canonical execution · A* and explicitly accepted PPO profiles · Training controls disabled')
    st.markdown('**Current recorded stage:** '+str(state.get('stage','not recorded')))
    st.subheader('Latest recorded experiment state');st.write(state.get('next_action','No experiment state recorded.'))
    st.subheader('Recent missions in this session')
    recent=st.session_state.get('recent_missions',[])
    if recent:st.dataframe(recent,use_container_width=True,hide_index=True)
    else:st.info('No missions have been executed in this browser session.')
    st.subheader('Recorded research history')
    rows=experiment_rows()
    st.dataframe([{k:r[k] for k in ('phase','experiment','stage','seed','family','success (%)','accepted','source')} for r in rows if r['controller']=='ppo'],use_container_width=True,hide_index=True)
    st.warning('Development validation is repeatedly used for selection. Failed configurations remain visible. Protected final/shift banks are not executed here.')

def remember(result):
    recent=st.session_state.get('recent_missions',[])
    recent.append({'mission':result['mission_id'],'scenario':result['scenario_id'],'controller':result['controller']['effective_controller'],
        'success':result['success'],'steps':result['steps'],'collisions':result['collisions']})
    st.session_state['recent_missions']=recent[-5:]

def settings():
    st.header('Display settings');st.caption('Display settings never change canonical transitions, mission budgets, reward or learned-policy inputs.')
    st.checkbox('Coordinate labels',value=st.session_state.get('display_coordinates',True),key='display_coordinates')
    st.checkbox('Executed-path overlay',value=st.session_state.get('display_executed_path',True),key='display_executed_path')
    st.slider('Playback speed',.1,1.,st.session_state.get('display_playback_speed',.5),key='display_playback_speed')
    st.checkbox('Controller-provided planned route',value=False,disabled=True)
    st.caption('Planned route display is disabled because the current trajectory contract does not record a per-step proposed plan.')

def diagnostics():
    import importlib.metadata
    from .research import load_json
    from ..rl.combined.application import CurriculumService
    st.header('Diagnostics')
    st.write({'service_mode':'in-process canonical service; FastAPI uses the same runner',
        'observation_schema':'manufacturing_observation_v2','reward':'reward_v1 external',
        'dependencies':{p:importlib.metadata.version(p) for p in ('streamlit','fastapi','torch','stable-baselines3')}})
    catalog=CurriculumService().catalog()
    st.dataframe([{k:p[k] for k in ('stage','training_seed','experiment','checkpoint_sha256','available','fallback_allowed')} for p in catalog],use_container_width=True,hide_index=True)
    st.subheader('Acceptance gates');st.json(load_json('reports/rehabilitation_phase2d/ACCEPTANCE_GATE_STATUS.json',{}))
    st.caption('Private diagnostic logs remain local. No local usernames, machine names, credentials or absolute filesystem paths are shown.')

def configured_scenario(service):
    from ..domain import Scenario,ScenarioRole
    st.subheader('Explicit manufacturing scenario')
    columns=st.columns(3)
    grid=columns[0].number_input('Grid dimension',4,12,6)
    robot_text=columns[1].text_input('Robot start (row,col)','0,0')
    budget=columns[2].number_input('Mission step budget',10,300,60)
    mode=st.selectbox('Observation mode',['full','partial'])
    task_text=st.text_area('Tasks in externally specified priority order (JSON)',
        '[{"task_id":"task-0","item":"A","pickup":[0,1],"dropoff":[5,5],"priority":3}]')
    walls_text=st.text_input('Static obstacle cells (row,col; row,col)','1,0;1,1;1,2;1,3;1,4')
    events_text=st.text_area('Dynamic event schedule (JSON)','[]')
    st.caption('Explicit scenario execution currently supports A*. Accepted PPO profiles require their frozen compatible curriculum scenario; use Accepted curriculum replay.')
    try:
        point=lambda text:[int(x.strip()) for x in text.split(',')]
        tasks=json.loads(task_text)
        priorities=[t.get('priority',1) for t in tasks]
        if priorities!=sorted(priorities,reverse=True):raise ValueError('Tasks must be listed in descending external priority order')
        scenario=Scenario.from_dict({'scenario_id':'configured-development','grid_shape':[int(grid),int(grid)],
            'initial_robot':point(robot_text),'static_obstacles':[point(x.strip()) for x in walls_text.split(';') if x.strip()],
            'tasks':tasks,'max_steps':int(budget),'seed':0,'dynamic_events':json.loads(events_text),
            'observation_mode':mode,'role':ScenarioRole.DEVELOPMENT.value,'operating_mode':'explicit'})
        with st.expander('Validated scenario and task plan',expanded=False):st.json(scenario.to_dict())
    except (ValueError,TypeError,KeyError) as error:show_error(ValueError('Invalid explicit mission configuration: '+str(error)));return
    if st.button('Start configured mission',type='primary'):
        try:
            result=service.run_scenario(scenario,controller='astar',allow_fallback=False).to_dict()
            st.session_state['configured_result']=result;remember(result)
        except Exception as error:show_error(error)
    if 'configured_result' in st.session_state:render_replay(st.session_state['configured_result'],key='configured')
