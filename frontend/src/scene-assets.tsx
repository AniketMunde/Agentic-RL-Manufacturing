import { useEffect, useLayoutEffect, useMemo, useRef, type RefObject, type ComponentRef } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import { Billboard, OrbitControls } from '@react-three/drei'
import { CanvasTexture, Group, OrthographicCamera, SRGBColorSpace, Vector3 } from 'three'
import type { Cell } from './types'

export function FitCamera({ rows, cols, controls, report }: { rows: number; cols: number; controls: RefObject<ComponentRef<typeof OrbitControls> | null>; report: (w: number, h: number) => void }) {
  const { camera, size, invalidate } = useThree()
  useLayoutEffect(() => {
    if (!(camera instanceof OrthographicCamera)) return
    const target = new Vector3(0, .28, 0);camera.position.set(7, 9, 8).add(target);camera.lookAt(target);camera.updateMatrixWorld(true)
    const corners = [-cols / 2, cols / 2].flatMap(x => [0, 1].flatMap(y => [-rows / 2, rows / 2].map(z => new Vector3(x, y, z).applyMatrix4(camera.matrixWorldInverse))))
    const extent = (axis: 'x' | 'y') => Math.max(...corners.map(p => p[axis])) - Math.min(...corners.map(p => p[axis]))
    camera.zoom = Math.min(size.width / (extent('x') * 1.07), size.height / (extent('y') * 1.07));camera.updateProjectionMatrix()
    if (controls.current) { controls.current.target.copy(target);controls.current.minZoom = camera.zoom * .5;controls.current.maxZoom = camera.zoom * 4;controls.current.update();controls.current.saveState() }
    const floor = [-cols / 2, cols / 2].flatMap(x => [-rows / 2, rows / 2].map(z => new Vector3(x, 0, z).project(camera)))
    report((Math.max(...floor.map(p => p.x)) - Math.min(...floor.map(p => p.x))) / 2, (Math.max(...floor.map(p => p.y)) - Math.min(...floor.map(p => p.y))) / 2)
    invalidate()
  }, [camera, size.width, size.height, rows, cols, controls, invalidate, report])
  return null
}

function StationLabel({ text }: { text: string }) {
  const texture = useMemo(() => {
    const canvas = document.createElement('canvas');canvas.width = 192;canvas.height = 72;const context = canvas.getContext('2d')!
    context.fillStyle = '#f6f9fc';context.fillRect(0, 0, 192, 72);context.fillStyle = '#29465b';context.font = 'bold 48px Segoe UI, sans-serif';context.textAlign = 'center';context.fillText(text, 96, 53)
    const result = new CanvasTexture(canvas);result.colorSpace = SRGBColorSpace;return result
  }, [text])
  useEffect(() => () => texture.dispose(), [texture])
  return <Billboard position={[0, .86, -.26]}><mesh><planeGeometry args={[.72, .28]}/><meshBasicMaterial map={texture} transparent/></mesh></Billboard>
}
export function Workstation({ cell, cols, rows, id, delivery = false }: { cell: Cell; cols: number; rows: number; id: string; delivery?: boolean }) {
  const color = delivery ? '#507cad' : '#3c8676'
  return <group position={[cell[1] - cols / 2 + .5, 0, cell[0] - rows / 2 + .5]}>
    <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, .012, 0]}><planeGeometry args={[.88, .88]}/><meshStandardMaterial color={delivery ? '#cfdeec' : '#c8ded4'} roughness={.9}/></mesh>
    {[-.38, .38].map(x => <mesh key={x} position={[x, .024, 0]}><boxGeometry args={[.035, .012, .79]}/><meshBasicMaterial color="#b29748"/></mesh>)}
    <mesh position={[0, .44, -.36]} castShadow><boxGeometry args={[.75, .12, .21]}/><meshStandardMaterial color={color} roughness={.6}/></mesh>
    {[-.27, .27].map(x => <mesh key={x} position={[x, .2, -.37]} castShadow><boxGeometry args={[.05, .4, .09]}/><meshStandardMaterial color="#677f91"/></mesh>)}
    <mesh position={[.23, .6, -.36]}><boxGeometry args={[.16, .2, .07]}/><meshStandardMaterial color="#2e495d"/></mesh><StationLabel text={id}/>
  </group>
}

export function Robot({ cell, cols, rows, carrying, movement, report }: { cell: Cell; cols: number; rows: number; carrying: boolean; movement: Cell | null; report: (position: Vector3) => void }) {
  const group = useRef<Group>(null);const target = useMemo(() => new Vector3(cell[1] - cols / 2 + .5, .2, cell[0] - rows / 2 + .5), [cell, cols, rows]);const initial = useRef(target.clone())
  const reduced = useMemo(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches, []);const invalidate = useThree(s => s.invalidate)
  useEffect(() => { invalidate() }, [target, invalidate])
  useFrame((_, dt) => { if (group.current) { if (reduced || group.current.position.distanceTo(target) < .001) group.current.position.copy(target);else { group.current.position.lerp(target, 1 - Math.exp(-dt * 18));invalidate() };report(group.current.position) } })
  const yaw = movement ? Math.atan2(-movement[1], -movement[0]) : 0
  return <group ref={group} position={initial.current}><group rotation={[0, yaw, 0]}>
    <mesh castShadow><boxGeometry args={[.58, .24, .73]}/><meshStandardMaterial color="#24628c" roughness={.45} metalness={.2}/></mesh>
    <mesh position={[0, .15, 0]} castShadow><boxGeometry args={[.51, .08, .64]}/><meshStandardMaterial color="#afc1ce" metalness={.4} roughness={.5}/></mesh>
    {[-.32, .32].flatMap(x => [-.23, .23].map(z => <mesh key={`${x},${z}`} position={[x, -.06, z]} rotation={[0, 0, Math.PI / 2]} castShadow><cylinderGeometry args={[.13, .13, .09, 16]}/><meshStandardMaterial color="#26323d" roughness={.95}/></mesh>))}
    <mesh position={[0, .24, -.19]} castShadow><cylinderGeometry args={[.1, .12, .14, 16]}/><meshStandardMaterial color="#20394d"/></mesh>
    <mesh position={[0, .32, -.19]}><cylinderGeometry args={[.1, .1, .035, 16]}/><meshStandardMaterial color="#80bddc" emissive="#305267" emissiveIntensity={.2}/></mesh>
    {movement && <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, .199, -.32]}><circleGeometry args={[.08, 3, Math.PI / 2]}/><meshBasicMaterial color="#e9f4fa"/></mesh>}
    {carrying && <group position={[0, .31, .12]}><mesh castShadow><boxGeometry args={[.37, .25, .31]}/><meshStandardMaterial color="#c6a06a" roughness={.9}/></mesh><mesh position={[0, .129, 0]}><boxGeometry args={[.06, .008, .32]}/><meshStandardMaterial color="#ecd7a6"/></mesh></group>}
  </group></group>
}
