import { createContext, useContext, useEffect, useRef, useState, type PropsWithChildren } from 'react'
import type { Mission, RequestError } from './types'
import { clampFrame } from './model'
function useSessionValue() {
  const [mission, setMission] = useState<Mission | null>(null)
  const [recent, setRecent] = useState<Mission[]>([])
  const [cursor, setCursor] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(2)
  const [errors, setErrors] = useState<RequestError[]>([])
  const [busy, setBusy] = useState(false)
  const mounted = useRef(true)
  useEffect(() => { mounted.current = true; return () => { mounted.current = false } }, [])
  const length = mission?.episode_result.trajectory.length ?? 0
  useEffect(() => {
    if (!playing) return
    const timer = window.setInterval(() => setCursor(c => {
      const next = clampFrame(c + 1, length)
      return next
    }), 1000 / speed)
    return () => window.clearInterval(timer)
  }, [playing, speed, length])
  useEffect(() => { if (cursor >= length) setPlaying(false) }, [cursor, length])
  async function execute(run: () => Promise<Mission>) {
    if (busy) return
    setBusy(true);setPlaying(false)
    try { const result = await run(); if (mounted.current) { setMission(result);setRecent(r => [result, ...r].slice(0, 6));setCursor(0) } }
    catch (e) { if (mounted.current) setErrors(r => [{ at: new Date().toLocaleTimeString(), message: e instanceof Error ? e.message : 'Request unavailable' }, ...r].slice(0, 20));throw e }
    finally { if (mounted.current) setBusy(false) }
  }
  function seek(frame: number) { setPlaying(false);setCursor(clampFrame(frame, length)) }
  return { mission, recent, cursor, playing, setPlaying, speed, setSpeed, seek, execute, busy, errors }
}
const Context = createContext<ReturnType<typeof useSessionValue> | null>(null)
export function SessionProvider({ children }: PropsWithChildren) { const value = useSessionValue();return <Context.Provider value={value}>{children}</Context.Provider> }
export function useSession() { const value = useContext(Context);if (!value) throw new Error('Session context missing');return value }
