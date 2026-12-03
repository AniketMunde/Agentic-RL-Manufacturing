import { lazy, Suspense, useRef, useState } from 'react'
import { Box, Grid2X2, Minus, Plus, RotateCcw, Move } from 'lucide-react'
import type { Cell, Episode, State } from './types'
import { isCarrying, movementAt, occupancyColor, sceneModel, sameCell } from './model'
import { Button, ErrorBoundary } from './ui'
const Scene3D = lazy(() => import('./Scene3D'))
export interface ViewProps { state: State; episode?: Episode; cursor?: number; predicted?: Cell[]; probabilities?: number[][]; alternative?: Cell[] }
export function GridView({ state, episode, cursor = 0, predicted, probabilities, alternative }: ViewProps) {
  const model = sceneModel(state);const [zoom, setZoom] = useState(1);const [pan, setPan] = useState([0, 0]);const [cell, setCell] = useState<Cell | null>(null)
  const drag = useRef<{ x: number; y: number; start: number[] } | null>(null)
  const [rows, cols] = model.shape;const size = 56;const pad = 22;const width = cols * size + pad * 2;const height = rows * size + pad * 2
  const direction = movementAt(episode, cursor);const rotation = direction ? Math.atan2(direction[1], -direction[0]) * 180 / Math.PI : 0
  const point = ([r, c]: Cell) => `${pad + (c + .5) * size},${pad + (r + .5) * size}`
  const path = episode ? [episode.trajectory[0]?.state_before.robot_pos, ...episode.trajectory.slice(0, cursor).map(s => s.state_after.robot_pos)].filter((c): c is Cell => !!c) : []
  function inspect(p: Cell) { setCell(p) }
  return <div className="floor-frame" data-testid="grid-view">
    <div className="camera-tools" role="group" aria-label="2D camera controls">
      <Button aria-label="Zoom in" onClick={() => setZoom(v => Math.min(v + .25, 2.5))}><Plus size={15}/></Button>
      <Button aria-label="Zoom out" onClick={() => setZoom(v => Math.max(v - .25, .6))}><Minus size={15}/></Button>
      <Button aria-label="Reset camera" onClick={() => { setZoom(1);setPan([0, 0]) }}><RotateCcw size={15}/></Button>
      <span><Move size={13}/> Drag to pan</span>
    </div>
    <svg role="img" tabIndex={0} aria-label="Canonical manufacturing occupancy grid; arrow keys pan" viewBox={`0 0 ${width} ${height}`} className="floor-svg"
      onKeyDown={e => { if (e.target !== e.currentTarget) return;const offset = ({ ArrowLeft: [-20, 0], ArrowRight: [20, 0], ArrowUp: [0, -20], ArrowDown: [0, 20] } as Record<string, number[]>)[e.key];if (offset) { e.preventDefault();setPan(p => [p[0] + offset[0], p[1] + offset[1]]) } }}
      onPointerDown={e => { if (e.button === 0) drag.current = { x: e.clientX, y: e.clientY, start: pan } }}
      onPointerMove={e => { if (drag.current && Math.hypot(e.clientX - drag.current.x, e.clientY - drag.current.y) > 3) { e.currentTarget.setPointerCapture(e.pointerId);const matrix = e.currentTarget.getScreenCTM();const sx = matrix ? 1 / matrix.a : 1;const sy = matrix ? 1 / matrix.d : 1;setPan([drag.current.start[0] + (e.clientX - drag.current.x) * sx, drag.current.start[1] + (e.clientY - drag.current.y) * sy]) } }}
      onPointerUp={e => { drag.current = null;if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId) }} onPointerCancel={() => { drag.current = null }}>
      <defs><pattern id="floor-dots" width="12" height="12" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".65" fill="#dce4ec"/></pattern></defs>
      <rect width={width} height={height} fill="url(#floor-dots)"/>
      <g data-testid="fitted-grid" transform={`translate(${pan[0]} ${pan[1]}) translate(${width / 2} ${height / 2}) scale(${zoom}) translate(${-width / 2} ${-height / 2})`}>
        {Array.from({ length: rows }, (_, r) => Array.from({ length: cols }, (_, c) => {
          const p: Cell = [r, c];const blocked = model.static.some(x => sameCell(x, p));const dynamic = model.dynamic.some(x => sameCell(x, p));const probability = probabilities?.[r]?.[c]
          const label = `Cell ${r},${c}: ${blocked ? 'static barrier' : dynamic ? 'dynamic obstacle' : 'free'}${probability == null ? '' : `; predicted occupancy ${probability.toFixed(2)}`}`
          return <g key={`${r}-${c}`} role="button" tabIndex={0} aria-label={label} onClick={() => inspect(p)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault();inspect(p) } }}>
            <rect x={pad + c * size} y={pad + r * size} width={size} height={size} fill={blocked ? '#6d7f91' : probability != null ? occupancyColor(probability) : '#fbfcfd'} stroke="#d5dfe8"/>
            {blocked && <path d={`M${pad + c * size + 8} ${pad + r * size + 9}h39v37H${pad + c * size + 8}Z`} fill="none" stroke="#9cabb9"/>}
            {dynamic && <g><rect x={pad + c * size + 8} y={pad + r * size + 8} width={40} height={40} rx="3" fill={probabilities ? 'none' : '#c1814f'} stroke="#8d512d" strokeWidth="2.5"/><path d={`M${pad + c * size + 11} ${pad + r * size + 42}h34`} stroke="#edc783" strokeWidth="4"/></g>}
            {probability != null && !blocked && <text x={pad + c * size + 6} y={pad + r * size + 14} className="grid-probability">{probability.toFixed(2)}</text>}
            <title>{label}</title>
          </g>
        }))}
        {Array.from({ length: cols }, (_, c) => <text key={c} x={pad + (c + .5) * size} y={pad - 12} className="grid-label" textAnchor="middle">{c}</text>)}
        {Array.from({ length: rows }, (_, r) => <text key={r} x={pad - 15} y={pad + (r + .56) * size} className="grid-label" textAnchor="middle">{r}</text>)}
        {path.length > 1 && <polyline points={path.map(point).join(' ')} fill="none" stroke="#2371a8" strokeWidth="3.5" opacity=".75"/>}
        {alternative && <polyline points={[model.robot, ...alternative].map(point).join(' ')} fill="none" stroke="#8461a3" strokeWidth="6" strokeDasharray="2 7"/>}
        {predicted && <polyline points={[model.robot, ...predicted].map(point).join(' ')} fill="none" stroke="#a76a0f" strokeWidth="3.5" strokeDasharray="8 5"/>}
        {model.tasks.map((t, i) => <g key={t.task_id} opacity={t.status === 'completed' ? .4 : 1}>
          <rect x={pad + t.pickup[1] * size + 8} y={pad + t.pickup[0] * size + 10} width="40" height="34" rx="4" fill="#e0efea" stroke="#387565" strokeWidth="2"/>
          <path d={`M${pad + t.pickup[1] * size + 11} ${pad + t.pickup[0] * size + 14}h34`} stroke="#387565" strokeWidth="3"/>
          <text x={pad + (t.pickup[1] + .5) * size} y={pad + (t.pickup[0] + .5) * size + 4} textAnchor="middle" className="station-label">P{i + 1}</text>
          <rect x={pad + t.dropoff[1] * size + 8} y={pad + t.dropoff[0] * size + 10} width="40" height="34" rx="4" fill="#e1eaf4" stroke="#54749c" strokeWidth="2"/>
          <path d={`M${pad + t.dropoff[1] * size + 11} ${pad + t.dropoff[0] * size + 14}h34`} stroke="#54749c" strokeWidth="3"/>
          <text x={pad + (t.dropoff[1] + .5) * size} y={pad + (t.dropoff[0] + .5) * size + 4} textAnchor="middle" className="station-label">D{i + 1}</text>
        </g>)}
        {model.target && <rect x={pad + model.target[1] * size + 4} y={pad + model.target[0] * size + 4} width={size - 8} height={size - 8} rx="4" stroke="#2875b0" strokeWidth="2" fill="none" strokeDasharray="4 3"/>}
        {episode?.trajectory.slice(0, cursor).filter(s => s.collision).map((s, i) => <g key={i}><circle cx={pad + (s.state_after.robot_pos[1] + .8) * size} cy={pad + (s.state_after.robot_pos[0] + .23) * size} r="9" fill="#fff0ee" stroke="#b34242"/><text x={pad + (s.state_after.robot_pos[1] + .8) * size} y={pad + (s.state_after.robot_pos[0] + .23) * size + 5} fill="#a03333" fontSize="16" textAnchor="middle">×</text></g>)}
        {episode?.trajectory.slice(0, cursor).filter(s => s.recovery).map((s, i) => <text key={i} x={pad + (s.state_after.robot_pos[1] + .15) * size} y={pad + (s.state_after.robot_pos[0] + .9) * size} fill="#9c7328" fontSize="10">R<title>{s.recovery?.reason}</title></text>)}
        <g data-testid="robot-2d" data-position={model.robot.join(',')} data-carrying={isCarrying(state)} data-direction={direction?.join(',') ?? 'unknown'} transform={`translate(${point(model.robot).replace(',', ' ')}) rotate(${rotation})`}>
          <rect x="-16" y="-14" width="5" height="10" rx="2" fill="#243542"/><rect x="11" y="-14" width="5" height="10" rx="2" fill="#243542"/><rect x="-16" y="5" width="5" height="10" rx="2" fill="#243542"/><rect x="11" y="5" width="5" height="10" rx="2" fill="#243542"/>
          <rect x="-12" y="-17" width="24" height="35" rx="6" fill="#23628f" stroke="white" strokeWidth="2"/><circle cy="-7" r="5" fill="#b8daed" stroke="#133d5b"/>
          {direction && <path d="M0-24l-4 5h8Z" fill="#23628f"/>}{isCarrying(state) && <rect data-testid="payload-2d" x="-8" y="1" width="16" height="13" rx="1" fill="#d9b67f" stroke="#99773f"/>}
        </g>
      </g>
    </svg>
    <div className="cell-inspector">{cell ? <>Cell [{cell.join(', ')}] · {model.static.some(c => sameCell(c, cell)) ? 'Static barrier' : model.dynamic.some(c => sameCell(c, cell)) ? 'Dynamic obstacle' : 'Free'}{probabilities && ` · Predicted occupancy ${probabilities[cell[0]][cell[1]].toFixed(2)}`}</> : 'Select a cell · direction arrow = last recorded displacement, when available'}</div>
  </div>
}
export function Viewport(props: ViewProps) {
  const [mode, setMode] = useState<'2d' | '3d'>('2d')
  return <div data-testid="canonical-view" data-state-step={props.state.step_count} data-robot={props.state.robot_pos.join(',')}>
    <div className="viewport-bar"><span className="eyebrow">FACTORY FLOOR <span className="muted">/ {props.state.grid_shape.join(' × ')}</span></span>
      <div className="segmented" aria-label="Visualization mode"><Button aria-pressed={mode === '2d'} onClick={() => setMode('2d')}><Grid2X2 size={14}/>2D</Button><Button aria-pressed={mode === '3d'} onClick={() => setMode('3d')}><Box size={14}/>3D</Button></div></div>
    {mode === '2d' ? <GridView {...props}/> : <ErrorBoundary fallback={<><p className="fallback-note">WebGL unavailable. Showing the synchronized 2D view.</p><GridView {...props}/></>}><Suspense fallback={<div className="floor-frame loading">Loading lightweight 3D renderer…</div>}><Scene3D {...props}/></Suspense></ErrorBoundary>}
    <div className="legend"><span><i className="robot-dot"/>Robot</span><span><i className="static-dot"/>Static barrier</span><span><i className="dynamic-dot"/>Dynamic obstacle</span><span className="legend-station">P Pickup / D Delivery</span><span><i className="path-dot"/>Executed</span>{props.predicted && <span><i className="predicted-dot"/>Predicted modal</span>}</div>
  </div>
}
