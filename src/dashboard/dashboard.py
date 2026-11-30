"""Functional Streamlit adapter to ExecutionService; no local episode semantics."""
from __future__ import annotations
from pathlib import Path
import sys
import time
import html
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0,str(PROJECT_ROOT))

from src.domain import ControllerAction, jsonable
from src.service import ExecutionService

DEFAULT_COMMAND = 'Move item A from Storage A to Assembly B'


def render_grid_html(state):
    empty='&#9633;'
    grid = [[empty for _ in range(state.grid_shape[1])] for _ in range(state.grid_shape[0])]
    def mark(point,label):
        x,y=point
        grid[x][y]=label if grid[x][y]==empty else grid[x][y]+' '+label
    for x,y in state.static_obstacles: grid[x][y] = '&#9632;'
    for x,y,_ in state.dynamic_blocks: grid[x][y] = 'X'
    if state.current_task_index < len(state.tasks):
        task = state.tasks[state.current_task_index]
        mark(task.pickup,'P')
        mark(task.dropoff,'D')
    mark(state.robot_pos,'R')
    return '<table style="border-collapse:collapse">' + ''.join(
        '<tr>'+''.join('<td style="width:32px;height:32px;border:1px solid #ccc;text-align:center">'+cell+'</td>' for cell in row)+'</tr>'
        for row in grid)+'</table>'


def task_table(state):
    return [jsonable(t) for t in state.tasks]


def run_live_episode(use_rl=False,max_steps=200,speed=0.,*,command=DEFAULT_COMMAND,seed=0,
                     allow_fallback=False,service=None,on_step=None):
    service = service or ExecutionService()
    grid_box,metrics_box,action_box,task_box,recovery_box = [st.empty() for _ in range(5)]
    actions,recoveries = [],[]
    def display(record):
        state = record.state_after
        actions.append({'step':record.step,'effective_controller':record.controller,'action':record.action.name,
                        'robot_position':state.robot_pos,'collision':record.collision,'reward':record.reward})
        if record.recovery: recoveries.append(jsonable(record.recovery))
        grid_box.markdown(render_grid_html(state),unsafe_allow_html=True)
        metrics_box.write({'steps':record.step,'total_reward':record.cumulative_reward,
                           'collisions':record.cumulative_collisions,'tasks_completed':state.current_task_index})
        task_box.dataframe(task_table(state),use_container_width=True)
        action_box.dataframe(actions[-15:],use_container_width=True)
        recovery_box.write({'recovery_events':recoveries})
        if on_step: on_step(record)
        if speed: time.sleep(speed)
    outcome = service.run_command(command,controller='ppo' if use_rl else 'astar',seed=seed,
        max_steps=max_steps,allow_fallback=allow_fallback,on_step=display)
    st.write({'requested_controller':outcome['episode_result']['controller']['requested_controller'],
              'effective_controller':outcome['episode_result']['controller']['effective_controller'],
              'fallback_reason':outcome['episode_result']['controller']['fallback_reason'],
              'termination_reason':outcome['episode_result']['termination_reason']})
    return outcome


def main():
    st.set_page_config(page_title='Agentic RL Manufacturing Simulator',layout='wide')
    st.title('Agentic RL Manufacturing Live Simulator')
    st.write('R Robot | P Active pickup | D Active dropoff | black square Static obstacle | X Dynamic block')
    command = st.text_input('Natural Language Task',DEFAULT_COMMAND)
    service = ExecutionService()
    try:
        plan = service.plan(command)
        st.subheader('Validated mission')
        st.json(jsonable(plan))
    except ValueError as exc:
        st.error(str(exc))
        return
    col1,col2,col3 = st.columns(3)
    with col1:
        use_rl = st.checkbox('Use PPO RL Agent',value=False)
        allow_fallback = st.checkbox('Allow reported A* fallback',value=False)
    with col2:
        max_steps = st.slider('Max Steps',10,300,200)
        seed = st.number_input('Scenario seed',min_value=0,max_value=2**31-1,value=0,step=1)
    with col3:
        speed = st.slider('Animation Speed',0.,1.,0.)
    if st.button('Run Live Simulation'):
        try:
            outcome = run_live_episode(use_rl,max_steps,speed,command=command,seed=seed,
                                       allow_fallback=allow_fallback,service=service)
            st.session_state['last_result'] = outcome
            st.subheader('Final Episode Result')
            st.json(outcome['episode_result'])
        except ValueError as exc:
            st.error(str(exc))


if __name__ == '__main__':
    main()
