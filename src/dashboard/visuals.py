"""Pure SVG rendering of canonical state/records; no transition or reward logic."""
import html

COLORS={'robot':'#194d77','pickup':'#4b84b5','delivery':'#31856a','wall':'#435367','dynamic':'#c7753c','goal':'#357e9d'}

def render_state_svg(state,*,records=(),coordinates=True,executed_path=True,planned_path=None):
    rows,cols=state.grid_shape;cell=48;pad=30;width=cols*cell+pad*2;height=rows*cell+pad*2
    def center(point):return pad+(point[1]+.5)*cell,pad+(point[0]+.5)*cell
    overlap='X R' if any((r,c)==state.robot_pos for r,c,_ in state.dynamic_blocks) else 'R'
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Manufacturing mission grid" viewBox="0 0 {width} {height}" style="width:100%;max-height:510px;background:#f7f9fb;border:1px solid #dbe2e9;border-radius:4px">',
        '<title>Actual canonical manufacturing state</title>',f'<desc>Robot {state.robot_pos}; {overlap}; active task {state.current_task_index}</desc>',
        '<defs><pattern id="blockhatch" width="7" height="7" patternUnits="userSpaceOnUse"><path d="M0,7 L7,0" stroke="#bd6f35" stroke-width="2"/></pattern></defs>']
    for row in range(rows):
        for col in range(cols):
            parts.append(f'<rect x="{pad+col*cell}" y="{pad+row*cell}" width="{cell}" height="{cell}" fill="white" stroke="#e0e6ec"/>')
    if coordinates:
        for row in range(rows):parts.append(f'<text x="16" y="{pad+(row+.6)*cell}" font-size="10" fill="#66758a">{row}</text>')
        for col in range(cols):parts.append(f'<text x="{pad+(col+.45)*cell}" y="19" font-size="10" fill="#66758a">{col}</text>')
    for row,col in state.static_obstacles:
        parts.append(f'<rect data-marker="static" x="{pad+col*cell+3}" y="{pad+row*cell+3}" width="42" height="42" rx="2" fill="{COLORS["wall"]}"/>')
    for row,col,expiry in state.dynamic_blocks:
        parts.append(f'<rect data-marker="dynamic" x="{pad+col*cell+2}" y="{pad+row*cell+2}" width="44" height="44" fill="url(#blockhatch)" fill-opacity=".6" stroke="#bd6f35" stroke-width="2"/>')
    if executed_path and records:
        positions=[records[0].state_before.robot_pos]+[r.state_after.robot_pos for r in records]
        points=' '.join(f'{center(p)[0]},{center(p)[1]}' for p in positions)
        parts.append(f'<polyline data-marker="executed-path" points="{points}" fill="none" stroke="#88a6bf" stroke-width="3" stroke-linecap="round" opacity=".8"/>')
    if planned_path:
        points=' '.join(f'{center(p)[0]},{center(p)[1]}' for p in planned_path)
        parts.append(f'<polyline data-marker="controller-plan" points="{points}" fill="none" stroke="#946d38" stroke-width="2" stroke-dasharray="5 4"/>')
    for index,task in enumerate(state.tasks):
        completed=task.status=='completed';opacity='.35' if completed else '1'
        px,py=center(task.pickup);dx,dy=center(task.dropoff)
        parts.append(f'<rect data-marker="pickup" x="{px-19}" y="{py-19}" width="14" height="14" rx="2" fill="{COLORS["pickup"]}" opacity="{opacity}"/><text x="{px-15}" y="{py-8}" font-size="9" fill="white">P</text>')
        parts.append(f'<path data-marker="delivery" d="M{dx+12},{dy-22} l9,9 l-9,9 l-9,-9 Z" fill="{COLORS["delivery"]}" opacity="{opacity}"/>')
        if completed:parts.append(f'<text data-marker="completed-task" x="{dx-18}" y="{dy+18}" font-size="10" fill="#31856a">done</text>')
    if state.current_task_index<len(state.tasks):
        task=state.tasks[state.current_task_index];goal=task.dropoff if task.status=='picked' else task.pickup;x,y=center(goal)
        parts.append(f'<rect data-marker="active-goal" x="{x-21}" y="{y-21}" width="42" height="42" rx="4" fill="none" stroke="{COLORS["goal"]}" stroke-width="2" stroke-dasharray="4 2"/>')
    if records and records[-1].collision:
        x,y=center(records[-1].state_before.robot_pos)
        parts.append(f'<circle data-marker="collision" cx="{x}" cy="{y}" r="19" fill="none" stroke="#bd3b46" stroke-width="3"/>')
    x,y=center(state.robot_pos);carrying=state.current_task_index<len(state.tasks) and state.tasks[state.current_task_index].status=='picked'
    parts.append(f'<circle data-marker="robot" cx="{x}" cy="{y}" r="13" fill="{COLORS["robot"]}" stroke="white" stroke-width="2"/>')
    if carrying:parts.append(f'<rect data-marker="carrying" x="{x-5}" y="{y-5}" width="10" height="10" rx="1" fill="#efd6a1"/>')
    else:parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="white"/>')
    if records and int(records[-1].action)<4:
        dr,dc=((-1,0),(1,0),(0,-1),(0,1))[int(records[-1].action)]
        parts.append(f'<path data-marker="direction" d="M{x+dc*17},{y+dr*17} l{(-dc-dr)*5},{(-dr+dc)*5} l{dr*10},{-dc*10} Z" fill="#194d77"/>')
    parts.append('</svg>');return ''.join(parts)

def legend():
    return 'Robot: navy circle · Pickup: blue P · Delivery: green diamond · Active goal: dashed outline · Static: charcoal · Dynamic: amber hatch · Executed history: muted blue · Collision: red ring'
