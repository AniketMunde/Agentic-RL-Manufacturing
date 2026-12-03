import { useCallback, useMemo, useRef, type ComponentRef } from 'react'
import { Canvas } from '@react-three/fiber'
import { Line, OrbitControls } from '@react-three/drei'
import { OrthographicCamera, Vector3 } from 'three'
import { Minus, Plus, RotateCcw } from 'lucide-react'
import { Button } from './ui'
import { isCarrying, movementAt, sceneModel } from './model'
import { FitCamera, Robot, Workstation } from './scene-assets'
import { GridView, type ViewProps } from './Viewport'
import type { Cell } from './types'
function webglAvailable() {
  const canvas = document.createElement('canvas')
  try { const context = canvas.getContext('webgl2');if (!context) return false;context.getExtension('WEBGL_lose_context')?.loseContext();return true } catch { return false }
}
export default function Scene3D(props: ViewProps) {
  const available = useMemo(webglAvailable, []);const model = sceneModel(props.state);const [rows, cols] = model.shape
  const container = useRef<HTMLDivElement>(null);const controls = useRef<ComponentRef<typeof OrbitControls>>(null)
  const redraw = useRef<() => void>(() => {})
  const fitted = useCallback((w: number, h: number) => { if (container.current) { container.current.dataset.floorWidth = String(w);container.current.dataset.floorHeight = String(h) } }, [])
  function report(position: Vector3) {
    const value = [position.z + rows / 2 - .5, position.x + cols / 2 - .5].map(v => v.toFixed(3)).join(',')
    if (container.current && container.current.dataset.renderedCell !== value) container.current.dataset.renderedCell = value
  }
  function zoom(factor: number) { const orbit = controls.current;if (orbit) { if (orbit.object instanceof OrthographicCamera) { orbit.object.zoom = Math.min(orbit.maxZoom, Math.max(orbit.minZoom, orbit.object.zoom / factor));orbit.object.updateProjectionMatrix() };orbit.update();redraw.current() } }
  const pos = ([r, c]: Cell, y = .2): [number, number, number] => [c - cols / 2 + .5, y, r - rows / 2 + .5]
  if (!available) return <><p className="fallback-note">WebGL unavailable. Showing the synchronized 2D view.</p><GridView {...props}/></>
  return <div ref={container} className="floor-frame scene-3d" data-testid="scene-3d" data-position={model.robot.join(',')} data-step={model.step} data-carrying={isCarrying(props.state)}>
    <div className="camera-tools"><Button aria-label="Zoom 3D in" onClick={() => zoom(.85)}><Plus size={15}/></Button><Button aria-label="Zoom 3D out" onClick={() => zoom(1.15)}><Minus size={15}/></Button><Button aria-label="Reset 3D camera" onClick={() => controls.current?.reset()}><RotateCcw size={15}/></Button></div>
    <Canvas orthographic frameloop="demand" shadows dpr={[1, 1.5]} camera={{ position: [7, 9, 8], zoom: 50 }} onCreated={({ invalidate }) => { redraw.current = invalidate }} gl={{ antialias: true, powerPreference: 'low-power' }}>
      <color attach="background" args={['#e9edf1']}/><ambientLight intensity={1.3}/><directionalLight position={[3, 10, 4]} intensity={2.2} castShadow shadow-mapSize={[1024, 1024]} shadow-camera-left={-8} shadow-camera-right={8} shadow-camera-top={8} shadow-camera-bottom={-8} shadow-bias={-.001}/>
      <mesh rotation={[-Math.PI / 2, 0, 0]} receiveShadow><planeGeometry args={[cols, rows]}/><meshStandardMaterial color="#cbd2d8" roughness={.95}/></mesh>
      {Array.from({ length: rows + 1 }, (_, r) => <Line key={'row' + r} points={[[-cols / 2, .008, r - rows / 2], [cols / 2, .008, r - rows / 2]]} color="#a1b0bc" lineWidth={.7}/>)}
      {Array.from({ length: cols + 1 }, (_, c) => <Line key={'col' + c} points={[[c - cols / 2, .008, -rows / 2], [c - cols / 2, .008, rows / 2]]} color="#a1b0bc" lineWidth={.7}/>)}
      {model.static.map((p, i) => <group key={'s' + i} position={pos(p, 0)}><mesh position={[0, .31, 0]} castShadow receiveShadow><boxGeometry args={[.9, .62, .9]}/><meshStandardMaterial color="#65798a" metalness={.15} roughness={.7}/></mesh><mesh position={[0, .625, 0]}><boxGeometry args={[.72, .015, .07]}/><meshStandardMaterial color="#c8ae59"/></mesh></group>)}
      {model.dynamic.map((p, i) => <group key={'d' + i} position={pos(p, 0)}><mesh position={[0, .26, 0]} castShadow><boxGeometry args={[.67, .52, .67]}/><meshStandardMaterial color="#b9763e" roughness={.9}/></mesh><mesh position={[0, .53, 0]}><boxGeometry args={[.68, .025, .09]}/><meshStandardMaterial color="#f0c77b"/></mesh></group>)}
      {model.tasks.map((t, i) => <group key={t.task_id}><Workstation cell={t.pickup} cols={cols} rows={rows} id={'P' + (i + 1)}/><Workstation cell={t.dropoff} cols={cols} rows={rows} id={'D' + (i + 1)} delivery/></group>)}
      {model.target && <mesh rotation={[-Math.PI / 2, 0, 0]} position={pos(model.target, .14)}><ringGeometry args={[.39, .45, 28]}/><meshBasicMaterial color="#2675b5"/></mesh>}
      {props.episode?.trajectory.slice(0, props.cursor).map((s, i) => <mesh key={'p' + i} position={pos(s.state_after.robot_pos, .02)} rotation={[-Math.PI / 2, 0, 0]}><circleGeometry args={[s.collision || s.recovery ? .17 : .07, 10]}/><meshBasicMaterial color={s.collision ? '#b34242' : s.recovery ? '#9c7328' : '#2c75a6'}/></mesh>)}
      {!!props.episode?.trajectory.length && (props.cursor ?? 0) > 0 && <Line points={[pos(props.episode.trajectory[0].state_before.robot_pos, .03), ...props.episode.trajectory.slice(0, props.cursor).map(s => pos(s.state_after.robot_pos, .03))]} color="#2871a0" lineWidth={2}/>}
      <Robot key={props.state.mission_id} cell={model.robot} cols={cols} rows={rows} carrying={isCarrying(props.state)} movement={movementAt(props.episode, props.cursor)} report={report}/><OrbitControls ref={controls} makeDefault maxPolarAngle={Math.PI / 2.2} enableDamping/>
      <FitCamera rows={rows} cols={cols} controls={controls} report={fitted}/>
    </Canvas>
    <div className="cell-inspector">Drag to orbit · right-drag to pan · scroll to zoom. Station fixtures are markers, not collision geometry. Step {model.step}.</div>
  </div>
}
