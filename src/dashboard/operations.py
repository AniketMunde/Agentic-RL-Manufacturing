"""Five-workspace application; execution and inspection consume canonical records."""
import json,time
import numpy as np
import streamlit as st
from ..domain import EnvironmentState
from ..rl.phase4.service import PlanningService,OUT,RAW,ROOT,CONTROLLERS
from ..rl.combined.control import read
from .visuals import render_state_svg,legend
from .workspace import render_replay,remember,show_error

LABELS={'astar':'Classical A*','greedy':'Greedy (diagnostic baseline)','deterministic_mpc':'Deterministic public-rule MPC (development reference)',
    'risk_neutral_mpc':'Risk-neutral probabilistic MPC (experimental)','risk_aware_mpc':'Risk-aware probabilistic MPC (experimental)'}

def metrics():return read(OUT/'metrics.json') if (OUT/'metrics.json').exists() else None

def overview():
    from ..rl.combined.application import CurriculumService
    st.header('Manufacturing research operations')
    st.caption('Local manufacturing simulation, canonical mission execution and controlled planning research. No physical robot or autonomous-driving system.')
    catalog=CurriculumService().catalog();st.subheader('Available capabilities')
    st.dataframe([{'Capability':'Classical A*','Status':'Supported classical navigation','Scope':'Validated reachable manufacturing scenarios'},
        {'Capability':'Historical PPO Stage1/2','Status':f"{sum(p['available'] for p in catalog)} accepted profiles available",'Scope':'Frozen compatible curriculum scenarios only'},
        {'Capability':'Predictive planners','Status':'Development references / experimental','Scope':'Partial6x6 Phase4 bank; no learned controller substitution'},
        {'Capability':'Stage3 neural navigation / learned world models','Status':'Not accepted','Scope':'Historical negative results retained'}],use_container_width=True,hide_index=True)
    value=metrics()
    if value:
        st.subheader('Latest matched planning benchmark')
        st.dataframe([{'Controller':LABELS[k],'Success':f"{v['success_rate']:.1%}",'Collisions/mission':round(v['mean_collisions'],3),'p95 action latency ms':round(v['latency_p95_ms'],2)} for k,v in value['summaries'].items()],use_container_width=True,hide_index=True)
        st.info('Probabilistic decision-value gate: '+('PASS' if value['decision_value_accepted'] else 'FAIL. Prefer A* when equally effective and cheaper.'))
    else:st.info('The frozen Phase4 benchmark is not complete. No benchmark statistics are fabricated.')
    st.caption('Mission Control executes supported scenarios. Predictive Planning inspects actual recorded candidates and forecasts. Model Evaluation preserves incompatible conditions separately. Diagnostics contains provenance, event logs and display settings.')
    if st.session_state.get('recent_missions'):st.dataframe(st.session_state['recent_missions'],use_container_width=True,hide_index=True)

def mission():
    st.subheader('Planning development mission')
    service=PlanningService();catalog=service.catalog();labels={f"{r['index']} | {r['group']} | {r['scenario_id']}":r['index'] for r in catalog}
    scenario=labels[st.selectbox('Planning scenario',list(labels))];controller=st.selectbox('Planning controller',list(CONTROLLERS),format_func=lambda x:LABELS[x])
    st.caption('All planning comparisons use partial public observations. Neural policies are absent. Experimental planners are not accepted operational replacements for A*.')
    speed=st.slider('Planning replay speed',.1,1.,.5);st.session_state['display_playback_speed']=speed
    if st.button('Start planning mission',type='primary'):
        try:
            with st.spinner('Executing the canonical mission…'):payload=service.run(scenario,controller,persist=True)
            st.session_state['phase4_result']=payload;remember(payload['episode_result']);st.session_state.pop('phase4_identity',None)
        except Exception as error:show_error(error)
    if 'phase4_result' in st.session_state:
        payload=st.session_state['phase4_result'];st.write({'Requested':payload['planning']['requested_controller'],'Effective':payload['planning']['effective_controller'],'Fallback':payload['planning']['fallback_occurred'],'Confirmed success':payload['episode_result']['success']})
        render_replay(payload['episode_result'],key='phase4')

def probability_svg(values):
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 348 348" style="width:100%;max-height:510px" aria-label="Predicted future occupancy probabilities">']
    for r in range(6):
        for col in range(6):
            q=float(values[r][col]);parts.append(f'<rect x="{30+col*48}" y="{30+r*48}" width="48" height="48" fill="rgb({247-int(100*q)},{249-int(100*q)},{251-int(75*q)})" stroke="#dce3e9"/><text x="{35+col*48}" y="{57+r*48}" font-size="11">{q:.2f}</text>')
    parts.append('</svg>');return ''.join(parts)

def predictive():
    st.header('Predictive Planning')
    view=st.radio('Planning view',['Candidate inspector','Model forecasts'],horizontal=True)
    if view=='Model forecasts':
        from .world_model import panel
        panel();return
    current=st.session_state.get('phase4_result')
    source=st.radio('Planning record source',['Last mission','Benchmark records'],index=0 if current else 1,horizontal=True)
    payload=current if source=='Last mission' else None
    if source=='Benchmark records':
        files=sorted(RAW.glob('example_*.json'),key=lambda p:('risk_aware_mpc' not in p.stem,p.stem))
        if not files:st.info('Run a planning development mission in Mission Control, or wait for saved benchmark records.');return
        file=st.selectbox('Recorded benchmark mission',files,format_func=lambda p:p.stem)
        payload=read(file)
    if not payload:st.info('No planning mission has executed in this session. Use Mission Control or select Benchmark records.');return
    result=payload['episode_result'];decisions=payload['planning']['decisions']
    st.caption('Recorded planning proposals are predicted futures, not executed paths. The actual environment executed only the selected first action and then replanned.')
    if not decisions:st.info('This classical controller did not generate candidate-sequence records. Choose a deterministic or probabilistic MPC mission.');return
    index=st.slider('Recorded planning decision',0,len(decisions)-1,0) if len(decisions)>1 else 0;plan=decisions[index]
    record=result['trajectory'][min(index,len(result['trajectory'])-1)];state=EnvironmentState.from_dict(record['state_before'])
    a,b=st.columns([2,1])
    with a:
        st.markdown(render_state_svg(state,planned_path=plan.get('predicted_modal_path',[])),unsafe_allow_html=True);st.caption(legend()+' · Dashed amber: predicted representative path, not execution')
    with b:
        st.write({'Requested':payload['planning']['requested_controller'],'Effective':payload['planning']['effective_controller'],'Selected sequence':plan.get('sequence'),
            'Executed first action':record['action'],'Expected cost':plan.get('expected_external_and_terminal_cost'),'Collision risk over horizon':plan.get('collision_probability_horizon'),
            'First-action collision risk':plan.get('collision_probability_first_action'),'Planning ms':round(plan['planning_ms'],3),'Particles':plan.get('particle_count',1),'Predictor':plan.get('predictor',payload['planning']['predictor_identity']),'Fallback':payload['planning']['fallback_occurred']})
    st.dataframe(plan.get('candidates',[]),use_container_width=True,hide_index=True)
    if plan.get('occupancy_probabilities'):
        step=st.selectbox('Predicted occupancy horizon',[1,2,3]);st.markdown(probability_svg(plan['occupancy_probabilities'][step-1]),unsafe_allow_html=True)
        st.caption('Empirical sampled environmental futures. Probabilities are forecasts from public history; future event schedules/lifetimes are hidden.')
    else:st.caption('The deterministic reference uses occupancy persistence and does not estimate collision probabilities.')

def evaluation():
    from . import research
    st.header('Model Evaluation');view=st.radio('Evaluation view',['Planning benchmarks','Historical learning','Compatible comparisons','Failure replay'],horizontal=True)
    if view=='Failure replay':research.laboratory(render_replay);return
    if view=='Compatible comparisons':research.comparisons();return
    if view=='Historical learning':
        st.warning('Stage3 PPO/BC/DAgger and neural transition models failed their acceptance gates. They are research records, not accepted operational capabilities.')
        sources=[('PPO from scratch / representation studies','reports/rehabilitation_phase2d/EXPERIMENT_REGISTRY.json'),('BC / expert-initialized PPO','reports/rehabilitation_phase2e/metrics.json'),
            ('DAgger / constrained inference','reports/rehabilitation_phase2f/part_a_metrics.json'),('Independent-head neural world model','reports/rehabilitation_phase2f/part_b_metrics.json'),('Temporal exogenous model','reports/phase3b/metrics.json')]
        st.dataframe([{'Experiment':name,'Evidence available':(ROOT/path).exists(),'Status':'Failed full operational/learned-value gate','Scope':'See source-specific banks, information access and costs'} for name,path in sources],use_container_width=True,hide_index=True)
        navigation=[]
        d=read(ROOT/'reports/rehabilitation_phase2d/EXPERIMENT_REGISTRY.json')
        for arm,label in [('A','Stage3 PPO original MLP'),('B','Stage3 PPO +23 features')]:
            runs=[r for r in d['runs'] if r['arm']==arm]
            navigation.append({'Controller':label,'Horizontal success':float(np.mean([r['selected_families']['id']['success_rate'] for r in runs])),
                'Vertical success':float(np.mean([r['selected_families']['cross']['success_rate'] for r in runs])),'Acceptance':d['decisions'][arm]})
        e=read(ROOT/'reports/rehabilitation_phase2e/metrics.json')
        for method,label in [('behavior_cloning','Behavior Cloning'),('expert_initialized_ppo','Expert-initialized PPO')]:
            navigation.append({'Controller':label,**{('Horizontal success' if f=='id' else 'Vertical success'):next(r['mean_success'] for r in e['methods'] if r['method']==method and r['family']==f) for f in ('id','cross')},'Acceptance':'FAIL'})
        f=read(ROOT/'reports/rehabilitation_phase2f/part_a_metrics.json')
        for method in ('dagger','constrained_dagger','constrained_bc'):
            navigation.append({'Controller':method,**{('Horizontal success' if family=='id' else 'Vertical success'):float(np.mean([r['success_rate'] for r in f['per_seed'] if r['method']==method and r['family']==family])) for family in ('id','cross')},'Acceptance':'PASS' if f['gates'][method] else 'FAIL'})
        st.subheader('Compatible Stage3 development banks');st.dataframe(navigation,use_container_width=True,hide_index=True)
        st.caption('Both frozen100-case families; three-seed means. Training budgets, expert supervision and feature representations differ. These are development results, not final evaluation.')
        w=read(ROOT/'reports/rehabilitation_phase2f/part_b_metrics.json');temporal=read(ROOT/'reports/phase3b/metrics.json')
        st.subheader('World-model experiments: separate contracts')
        st.dataframe([{'Experiment':'wm_public_v1, full-information one-step','Measured result':f"Position {np.mean([r['metrics']['position_accuracy'] for r in w['per_seed'] if r['kind']=='action_conditioned' and r['condition']=='evaluation']):.1%}",'Acceptance':w['accepted']},
            {'Experiment':'Temporal partial-observation residual events','Measured result':f"Balanced conditional Brier {np.mean([r['events']['balanced_brier'] for r in temporal['learned']]):.5f}",'Acceptance':temporal['learned_environment_accepted']}],use_container_width=True,hide_index=True)
        with st.expander('Detailed evidence'):
            name=st.selectbox('Research record',[n for n,_ in sources]);path=next(p for n,p in sources if n==name);st.json(read(ROOT/path))
        return
    value=metrics()
    if not value:st.info('The planning benchmark has not completed.');return
    group=st.selectbox('Benchmark condition',['all',*value['conditions']]);table=value['summaries'] if group=='all' else value['conditions'][group]
    st.dataframe([{'Controller':LABELS[k],**{key:v[key] for key in ('success_rate','mean_collisions','timeout_rate','external_reward','latency_p95_ms')}} for k,v in table.items()],use_container_width=True,hide_index=True)
    st.write({'Decision-value acceptance':value['decision_value_accepted'],'Matched complete benchmark':value['complete'],'Policy-independent event streams verified':value['policy_independent_events_verified']})
    with st.expander('Detailed measurements, paired uncertainty and risk calibration'):st.json({'measurements':table,'paired':value['paired_aware_vs_astar'],'risk':value['risk_calibration']})
    st.caption('Development results only. Stress conditions are separate from the primary Phase3B reference; empirical hazards remain frozen, including under changed event rates/lifetimes. Equal success does not establish superiority.')

def diagnostics():
    from . import workspace
    view=st.radio('Diagnostics view',['Controller and API status','Event logs','Display settings'],horizontal=True)
    if view=='Display settings':workspace.settings();return
    if view=='Event logs':
        st.header('Event logs');payload=st.session_state.get('phase4_result') or st.session_state.get('last_result')
        if not payload:st.info('No mission has executed in this session.');return
        result=payload['episode_result'];st.write({'Scenario':result['scenario_id'],'Controller':result['controller'],'Termination':result['termination_reason']})
        st.dataframe([{'Step':r['step'],'Action':r['action'],'Collision':r['collision'],'Reward':r['reward'],'Recovery':str(r['recovery']) if r['recovery'] else ''} for r in result['trajectory']],use_container_width=True,hide_index=True);return
    st.header('Diagnostics');st.caption('Canonical in-process execution is available. Remote API availability is measured only on request.')
    if st.button('Check local API status'):
        import httpx
        try:
            response=httpx.get('http://127.0.0.1:8000/health',timeout=2,trust_env=False);st.session_state['phase4_api_status']={'HTTP':response.status_code,**response.json()}
        except Exception:st.session_state['phase4_api_status']={'status':'Unavailable at configured local address'}
    st.write(st.session_state.get('phase4_api_status',{'API status':'Not checked'}))
    with st.expander('Controller contracts and historical acceptance'):workspace.diagnostics()
    st.caption('Known limits: browser visual verification previously unavailable; no physical robot or autonomous-driving certification. Detailed local logs remain outside ordinary error messages.')
