"""Compact experimental prediction workspace; never collects data or trains."""
import html
import numpy as np
import streamlit as st
from ..rl.phase2f.workspace import WorldWorkspace
from ..rl.phase2f.world import load_model
from ..rl.phase2f.model import EVENTS
from .workspace import show_error

@st.cache_resource(show_spinner=False)
def cached_model(checkpoint,sha256,kind):
    return load_model({'checkpoint':checkpoint,'sha256':sha256,'kind':kind})

@st.cache_data(show_spinner=False)
def saved_data(condition):return WorldWorkspace().data(condition)

def render_observation(grid,title,*,position=None,dynamic=None,carrying=False,complete=False,segment=None,predicted=False):
    cell=48;pad=30;size=348;robot=position or tuple(map(int,np.argwhere(grid[:,:,3]>.5)[0]))
    occ=grid[:,:,1]>.5 if dynamic is None else dynamic
    title=html.escape(title)
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{title}" viewBox="0 0 {size} {size+30}" style="width:100%;max-height:510px;background:#fff;border:1px solid #dce3e9"><title>{title}</title>',
        f'<text x="12" y="16" font-size="11" fill="#253047">{title}</text>']
    for r in range(6):
        for col in range(6):
            fill='#435367' if grid[r,col,0]>.5 else '#edc49a' if occ[r,col] else '#f7f9fb'
            parts.append(f'<rect x="{pad+col*cell}" y="{pad+r*cell}" width="{cell}" height="{cell}" fill="{fill}" stroke="#dde4e9"/>')
            for channel,label,color in ((4,'P','#3b739f'),(5,'D','#31856a')):
                if grid[r,col,channel]>.5:parts.append(f'<text x="{pad+col*cell+5}" y="{pad+r*cell+14}" font-size="11" fill="{color}">{label}</text>')
    goals=np.argwhere(grid[:,:,(5 if carrying else 4) if predicted else 6]>.5) if not complete else []
    if len(goals)==1:
        gr,gc=goals[0];parts.append(f'<rect data-marker="active-goal" x="{pad+gc*cell+2}" y="{pad+gr*cell+2}" width="36" height="36" fill="none" stroke="#357e9d" stroke-dasharray="4 2"/>')
    if segment:
        a,b=segment;coords=lambda p:(pad+(p[1]+.5)*cell,pad+(p[0]+.5)*cell)
        ax,ay=coords(a);bx,by=coords(b)
        if all(0<=v<6 for v in b):parts.append(f'<line data-marker="{"predicted" if predicted else "recorded"}-path" x1="{ax}" y1="{ay}" x2="{bx}" y2="{by}" stroke="#849eb4" stroke-width="3" stroke-dasharray="{4 if predicted else 0}"/>')
    if all(0<=v<6 for v in robot):
        x=pad+(robot[1]+.5)*cell;y=pad+(robot[0]+.5)*cell
        parts.append(f'<circle data-marker="robot" cx="{x}" cy="{y}" r="12" fill="#194d77" stroke="white" stroke-width="2"/>')
        if carrying:parts.append(f'<rect data-marker="carrying" x="{x-4}" y="{y-4}" width="8" height="8" fill="#efd6a1"/>')
    else:parts.append(f'<text x="22" y="{size}" fill="#bd3b46" font-size="10">Invalid predicted robot coordinates</text>')
    parts.append(f'<text x="22" y="{size+20}" font-size="10" fill="#576678">Task complete: {bool(complete)} | {"unexecuted prediction" if predicted else "recorded observation"}</text></svg>')
    return ''.join(parts)

def panel():
    st.header('World Model')
    from ..rl.phase2.protocol import ROOT
    if not (ROOT/'runs/phase3b/train.npz').is_file() or not (ROOT/'runs/phase2f/world_evaluation.npz').is_file():
        st.info('Forecast datasets/checkpoints are unavailable in this checkout. Historical metrics remain in Model Evaluation; raw research artifacts are excluded from the sanitized release.')
        return
    if st.radio('Prediction contract',['Original one-step','Structured temporal'],horizontal=True)=='Structured temporal':
        from .structured_world import panel as structured_panel
        structured_panel();return
    st.caption('Experimental action-conditioned, one-step transition prediction. Candidate actions are compared with saved simulator branches; this workspace performs no live execution or learning.')
    from ..rl.phase2f.common import OUT,read
    if (OUT/'part_b_metrics.json').is_file() and not read(OUT/'part_b_metrics.json')['accepted']:
        st.warning('Engineering acceptance failed. Collision, task-event and occupancy predictions remain unreliable. Research preview only; no planning or robot control.')
    service=WorldWorkspace()
    try:catalog=service.catalog()
    except Exception as error:show_error(error);return
    if not catalog:st.info('World-model checkpoints are not yet available.');return
    labels={f"{'Action conditioned' if e['kind']=='action_conditioned' else 'Action agnostic'} | seed {e['seed']} | {e['sha256'][:10]}":e for e in catalog}
    entry=labels[st.selectbox('Prediction model',list(labels))]
    condition=st.selectbox('Observation condition',['Full information','Partial observation'])
    role='evaluation' if condition=='Full information' else 'partial_evaluation'
    if role=='evaluation':st.caption('Full-information inputs include the publicly known next scheduled birth and current remaining lifetimes. This is not learned anticipation.')
    else:st.warning('Separate partial-observation condition: future births and lifetimes are absent. The full-information-trained model is not validated for equivalent partial-observation performance.')
    try:
        data=saved_data(role);focus=st.selectbox('Reference case',['All','Collision','Pickup','Delivery','Timeout','Move'])
        event={'Collision':0,'Pickup':1,'Delivery':2,'Timeout':6}
        keep=data['events'][:,event[focus]]>.5 if focus in event else data['motion']!=4 if focus=='Move' else np.ones(len(data['action']),bool)
        groups=np.unique(data['group_id'][keep])
        if not len(groups):st.info('No saved reference cases match this filter.');return
        group=st.selectbox('Recorded counterfactual group',[int(i) for i in groups])
        action=st.selectbox('Candidate action',[0,1,2,3,4],format_func=lambda a:['UP','DOWN','LEFT','RIGHT','STAY'][a])
        model=cached_model(entry['checkpoint'],entry['sha256'],entry['kind']);value=service.comparison(entry,data,group,action,model)
    except Exception as error:show_error(error);return
    st.caption(f"Checkpoint {entry['sha256']} | {entry['parameters']:,} parameters | measured inference {value['inference_ms']:.3f} ms | 0 new simulator transitions")
    one,two,three=st.columns(3)
    with one:st.markdown(render_observation(value['observed_grid'],'OBSERVED INPUT',carrying=value['observed_carrying'],complete=value['observed_complete']),unsafe_allow_html=True)
    with two:
        st.markdown(render_observation(value['observed_grid'],'PREDICTED NEXT - UNEXECUTED',position=value['predicted_position'],dynamic=value['predicted_dynamic'],
            carrying=value['predicted_events']['carrying'],complete=value['predicted_events']['task_complete'],segment=(value['observed_position'],value['predicted_position']),predicted=True),unsafe_allow_html=True)
    with three:
        st.markdown(render_observation(value['actual_grid'],'RECORDED CANONICAL NEXT',carrying=value['actual_events']['carrying'],complete=value['actual_events']['task_complete'],
            segment=(value['observed_position'],value['actual_position'])),unsafe_allow_html=True)
    st.subheader('Prediction errors')
    st.write({'Position matches':value['position_correct'],'Predicted position':value['predicted_position'],'Actual position':value['actual_position'],
        'Predicted reward':round(value['predicted_reward'],3),'Actual reward':round(value['actual_reward'],3),'Reward absolute error':round(value['reward_absolute_error'],3),'Dynamic occupancy IoU':round(value['dynamic_iou'],3)})
    st.dataframe([{'Event':event,'Predicted probability':round(value['event_probabilities'][event],3),'Predicted':value['predicted_events'][event],'Recorded actual':value['actual_events'][event]} for event in EVENTS],use_container_width=True,hide_index=True)
    st.caption(f"One-step predicted segment: {value['observed_position']} → {value['predicted_position']}. Recorded reference segment: {value['observed_position']} → {value['actual_position']}.")
    st.info('One-step prediction only. Autoregressive trajectories at horizons 3, 5 and 10 are not supported. Independent prediction heads can disagree; predicted events are never presented as executed outcomes.')
