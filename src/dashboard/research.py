"""Small immutable metadata views; trajectories are loaded individually on demand."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
from ..rl.phase2.protocol import ROOT
from .metadata_io import read_json

@st.cache_data(show_spinner=False)
def _immutable_metadata(relative,mtime_ns,size):
    return read_json(ROOT/relative)

def load_json(relative,default=None):
    path=ROOT/relative
    if not path.is_file():return default
    try:
        stat=path.stat()
        return _immutable_metadata(relative,stat.st_mtime_ns,stat.st_size)
    except (OSError,json.JSONDecodeError):
        st.warning('Recorded metadata is temporarily unavailable. Retry after the current update.')
        return default

def experiment_rows():
    rows=[]
    profiles={p['checkpoint_sha256']:p for p in load_json('reports/rehabilitation_phase2d/evidence/model_profiles.json',{}).get('profiles',[])}
    sources=[('Phase 2A','reports/rehabilitation_phase2/evidence/campaign_result.json'),
             ('Phase 2B/2C','reports/rehabilitation_phase2_combined/EXPERIMENT_REGISTRY.json'),
             ('Phase 2D','reports/rehabilitation_phase2d/EXPERIMENT_REGISTRY.json')]
    for phase,path in sources:
        data=load_json(path,{})
        for run in data.get('runs',[]):
            groups=run.get('selected_families',{'development' if run['stage']<3 else 'cross':run.get('selected_validation',{})})
            inspection=load_json(run['directory']+'/model_inspection.json',{})
            profile=profiles.get(run['selected_sha256'])
            for family,a in groups.items():
                if not a:continue
                arm=run.get('arm',run.get('experiment','original'))
                decision=data.get('decisions',{}).get(arm)
                accepted=(decision=='PASS' if decision in ('PASS','FAIL') else None) if phase!='Phase 2A' else False
                rows.append({'phase':phase,'experiment':arm,'stage':run['stage'],'seed':run['training_seed'],
                    'controller':'ppo','family':family,'role':'development validation' if family!='debug' else 'debugging',
                    'success (%)':100*a['success_rate'],'completion (%)':100*a['completion_rate'],
                    'collisions / episode':a['mean_collisions'],'timeout (%)':100*a['timeout_rate'],
                    'steps / episode':a['mean_steps_all'],'external reward':a['mean_reward_v1'],
                    'path efficiency on successes':a['path_efficiency_success_only'],'recovery / episode':a['mean_recovery_events'],
                    'inference ms':profile['inference_mean_ms'] if profile else a['mean_inference_ms'],
                    'inference timing scope':'100 cross initial observations, CPU1 thread' if profile else 'historical runner aggregate; timer resets at recovery',
                    'parameters':run.get('parameters',inspection.get('parameters')),
                    'collected transitions':run['actual_collected'],'learning seconds':run.get('learning_wall_seconds',run.get('training_wall_seconds')),
                    'accepted':accepted,'gate_status':decision or ('historical joint gate failed' if phase=='Phase 2A' else 'arm gate pending'),
                    'source':'historical' if phase!='Phase 2D' else 'newly measured',
                    'directory':run['directory'],'checkpoint':run['selected_sha256']})
    baseline=load_json('reports/rehabilitation_phase2/evidence/baselines.json',{})
    for row in baseline.get('rows',[]):
        if row['role']!='validation':continue
        rows.append({'phase':'Historical baselines','experiment':'classical/trivial','stage':row['stage'],'seed':None,
            'controller':row['controller'],'family':'development' if row['stage']<3 else 'cross','role':'development validation','success (%)':row['success_rate']*100,
            'completion (%)':row['completion_rate']*100,'collisions / episode':row['mean_collisions'],'timeout (%)':row['timeout_rate']*100,
            'steps / episode':row['mean_steps_all'],'external reward':row['mean_reward_v1'],
            'path efficiency on successes':row['path_efficiency_success_only'],'recovery / episode':row['mean_recovery_events'],
            'inference ms':row['mean_inference_ms'],'parameters':None,'collected transitions':0,'learning seconds':0,
            'accepted':None,'source':'historical','checkpoint':None,'directory':None})
    for row in load_json('reports/rehabilitation_phase2d/evidence/new_ID_baselines.json',{}).get('rows',[]):
        rows.append({'phase':'Phase 2D baselines','experiment':'classical/trivial','stage':3,'seed':None,
            'controller':row['controller'],'family':'id','role':'development validation','success (%)':row['success_rate']*100,
            'completion (%)':row['completion_rate']*100,'collisions / episode':row['mean_collisions'],'timeout (%)':row['timeout_rate']*100,
            'steps / episode':row['mean_steps_all'],'external reward':row['mean_reward_v1'],
            'path efficiency on successes':row['path_efficiency_success_only'],'recovery / episode':row['mean_recovery_events'],
            'inference ms':row['mean_inference_ms'],'parameters':None,'collected transitions':0,'learning seconds':0,
            'accepted':None,'source':'newly measured','checkpoint':None,'directory':None})
    return rows

def comparisons():
    st.header('Controller comparison');rows=experiment_rows()
    if not rows:st.info('No recorded experiment metadata is available.');return
    data=pd.DataFrame(rows)
    columns=st.columns(3)
    with columns[0]:stages=st.multiselect('Stage',sorted(data.stage.unique()),default=[3])
    with columns[1]:controllers=st.multiselect('Controller',sorted(data.controller.unique()),default=sorted(data.controller.unique()))
    with columns[2]:families=st.multiselect('Scenario family',sorted(data.family.unique()),default=sorted(data.family.unique()))
    columns=st.columns(3)
    with columns[0]:experiments=st.multiselect('Experiment',sorted(data.experiment.unique()),default=sorted(data.experiment.unique()))
    with columns[1]:seeds=st.multiselect('Training seed',[101,202,303],default=[101,202,303])
    with columns[2]:roles=st.multiselect('Development role',sorted(data.role.unique()),default=sorted(data.role.unique()))
    filtered=data[data.stage.isin(stages)&data.controller.isin(controllers)&data.family.isin(families)&data.experiment.isin(experiments)&data.role.isin(roles)&(data.seed.isna()|data.seed.isin(seeds))]
    st.caption('Recorded measurements. Repeated scenarios and training seeds are not independent test populations. Missing metrics are unavailable, not zero. Check inference timing scope before comparing latency: historical runner timers reset at recovery; separate CPU profiles use identical initial observations.')
    metric=st.selectbox('Chart metric',['success (%)','collisions / episode','timeout (%)','steps / episode','external reward','inference ms'])
    if len(filtered):
        chart=filtered.copy();chart['condition']=chart.phase+' | '+chart.experiment+' | '+chart.controller+' | '+chart.family+' | '+chart.seed.fillna('baseline').astype(str)
        st.bar_chart(chart.set_index('condition')[[metric]])
    st.dataframe(filtered.drop(columns=['directory'],errors='ignore'),use_container_width=True,hide_index=True)
    with st.expander('Evaluate one permitted development scenario'):
        stage=st.selectbox('Evaluation stage',[1,2,3,4,5])
        families=['id','cross','debug'] if stage==3 else ['cross','debug']
        family=st.selectbox('Evaluation family',families)
        from ..rl.phase2d.banks import load_family
        from ..rl.phase2.evaluation import load_bank,evaluate_policy
        scenarios=load_family(family,stage) if stage>=3 else load_bank(ROOT/'scenarios/phase2_v1',stage,'validation' if family=='cross' else 'debugging')
        names={s.scenario_id:s for s in scenarios}
        identity=st.selectbox('Evaluation scenario',list(names))
        controller=st.selectbox('Evaluation controller',['random','always_stay','greedy','astar'])
        st.caption('One actual canonical rollout; protected final/shift roles are unavailable. Accepted PPO profiles are executable in Mission control.')
        if st.button('Evaluate permitted development scenario'):
            try:
                import time
                from uuid import uuid4
                start=time.perf_counter();payload=evaluate_policy(stage,[names[identity]],controller)
                st.session_state['comparison_result']={**payload,'measured_wall_ms':1000*(time.perf_counter()-start)}
                directory=ROOT/'runs/phase2d/ui_evaluations';directory.mkdir(parents=True,exist_ok=True)
                (directory/(uuid4().hex+'.json')).write_text(json.dumps({'stage':stage,'family':family,'controller':controller,
                    'scenario_id':identity,'learning_transitions':0,**st.session_state['comparison_result']},indent=2),encoding='utf-8')
            except Exception as error:
                from .workspace import show_error
                show_error(error)
        if 'comparison_result' in st.session_state:
            payload=st.session_state['comparison_result'];st.write(payload['aggregate'])
            st.caption(f"Measured rollout plus serialization: {payload['measured_wall_ms']:.1f} ms. Single scenario; not an acceptance benchmark.")

def laboratory(render_replay):
    st.header('Experiment lab');phase2d=load_json('reports/rehabilitation_phase2d/EXECUTION_STATE.json',{})
    st.write({'current_stage':phase2d.get('stage','not available'),'new_learning_transitions':phase2d.get('new_collected',0),
              'next_permitted_action':phase2d.get('next_action','not available')})
    st.caption('Read-only research workspace. Opening this page never launches learning.')
    rows=[r for r in experiment_rows() if r['controller']=='ppo']
    if not rows:st.info('No completed learned-policy experiment is recorded.');return
    data=pd.DataFrame(rows);st.dataframe(data.drop(columns=['directory']),use_container_width=True,hide_index=True)
    candidates=[r for r in rows if r['directory']]
    labels={f"{r['phase']} | {r['experiment']} | S{r['stage']} | seed {r['seed']} | {r['family']}":r for r in candidates}
    choice=st.selectbox('Recorded run',list(labels));row=labels[choice]
    run_dir=ROOT/row['directory']
    # Only one run's compact manifests are read; raw trajectory files remain lazy.
    manifest=load_json(str((run_dir/'run_manifest.json').relative_to(ROOT)),{})
    evaluations=manifest.get('evaluations',[])
    if evaluations:
        curve=[]
        for evaluation in evaluations:
            family=evaluation.get('families',{}).get(row['family'],evaluation.get('evaluation',{}))
            if family:curve.append({'collected':evaluation['collected'],'success (%)':100*family['success_rate']})
        if curve:st.line_chart(pd.DataFrame(curve).set_index('collected'))
    if st.button('Load recorded failure/success replay'):
        selected=manifest.get('selected_at',manifest.get('selected_at_collected'))
        path=run_dir/(f"{row['family']}_{selected:06d}.json" if 'arm' in manifest else f'validation_{selected:06d}.json')
        if not path.exists():st.warning('Recorded trajectory is unavailable for this run.');return
        payload=json.loads(path.read_text(encoding='utf-8'));payload=payload.get('deterministic',payload)
        trajectories=payload.get('representative_trajectories',[])
        if not trajectories:st.warning('No representative trajectory was recorded.');return
        failure=next((x for x in trajectories if x['category']=='failure'),trajectories[0])
        st.session_state['diagnostic_replay']=failure['result']
    if 'diagnostic_replay' in st.session_state:
        st.warning('Recorded diagnostic trajectory. Failed policies are not enabled for ordinary mission execution.')
        replay=st.session_state['diagnostic_replay']
        render_replay(replay,key='diagnostic')
        with st.expander('Compare recorded outcomes on this exact scenario'):
            outcomes=load_json('reports/rehabilitation_phase2d/evidence/recorded_scenario_outcomes.json',{})
            same=[r for r in outcomes.get('rows',[]) if r['scenario_id']==replay['scenario_id']]
            if same:
                st.caption('Saved outcomes for the identical development scenario. Each row retains actual controller, failure costs and checkpoint; no new execution or policy promotion.')
                st.dataframe(same,use_container_width=True,hide_index=True)
            else:st.info('No other saved outcome is indexed for this scenario.')
    with st.expander('Acceptance and protocol provenance'):
        st.json(load_json('reports/rehabilitation_phase2d/ACCEPTANCE_GATE_STATUS.json',{}))
        st.json({'checkpoint':row['checkpoint'],'stage':row['stage'],'experiment':row['experiment']})
