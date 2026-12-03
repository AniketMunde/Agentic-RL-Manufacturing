import { useState } from 'react'
import { Pause, Play, RotateCcw, SkipForward, ArrowRight } from 'lucide-react'
import { api } from './api'
import { useSession } from './session'
import { useCatalog, useHealth, useProfiles } from './queries'
import { actions, controllerNames, number, stateAt } from './model'
import { Button, Empty, Field, Notice, Panel, Status } from './ui'
import { Viewport } from './Viewport'
import type { Controller, Episode } from './types'

export function PlaybackControls() {
  const { mission, cursor, seek, playing, setPlaying, speed, setSpeed } = useSession();if (!mission) return null
  const length = mission.episode_result.trajectory.length
  return <div className="playback">
    <div className="playback-row"><div className="flex items-center gap-2">
      <Button aria-label={playing ? 'Pause playback' : 'Resume playback'} onClick={() => setPlaying(!playing)} disabled={!playing && cursor >= length}>{playing ? <Pause size={15}/> : <Play size={15}/>}<span>{playing ? 'Pause' : 'Play'}</span></Button>
      <Button aria-label="Single step" onClick={() => seek(cursor + 1)} disabled={cursor >= length}><SkipForward size={15}/></Button>
      <Button aria-label="Reset playback" onClick={() => seek(0)}><RotateCcw size={15}/></Button>
    </div><span className="mono">{cursor.toString().padStart(2, '0')} / {length.toString().padStart(2, '0')}</span>
      <Field label="Playback speed"><select aria-label="Playback speed" value={speed} onChange={e => setSpeed(Number(e.target.value))}>{[.5, 1, 2, 4, 8].map(n => <option key={n} value={n}>{n} steps/s</option>)}</select></Field></div>
    <input type="range" aria-label="Mission timeline" min={0} max={length} value={cursor} onChange={e => seek(Number(e.target.value))}/>
    <p className="fine">Recorded mission playback. Backend execution has completed; these controls only change the viewed frame.</p>
  </div>
}
export function MissionInspector({ episode, cursor }: { episode: Episode; cursor: number }) {
  const state = stateAt(episode, cursor);const record = episode.trajectory[cursor - 1];const active = state.tasks[state.current_task_index]
  return <div className="inspector-stack">
    <Panel title="Viewed playback state" aside={<Status>{cursor === 0 ? 'Initial frame' : cursor === episode.steps ? 'Final frame' : 'Intermediate frame'}</Status>}>
      <dl className="details"><dt>Viewed frame</dt><dd data-testid="frame-label">{state.step_count}</dd><dt>Robot position</dt><dd data-testid="position-label">[{state.robot_pos.join(', ')}]</dd><dt>Current action</dt><dd>{record ? actions[record.action] : 'Not started'}</dd><dt>Active target</dt><dd>{active ? `[${(active.status === 'picked' ? active.dropoff : active.pickup).join(', ')}]` : 'Complete'}</dd><dt>Task progress</dt><dd>{state.current_task_index} / {state.tasks.length}</dd><dt>Reward so far</dt><dd>{number(record?.cumulative_reward ?? 0, 2)}</dd><dt>Collision attempts</dt><dd>{record?.cumulative_collisions ?? 0}</dd><dt>Recovery events</dt><dd>{episode.trajectory.slice(0, cursor).filter(s => s.recovery).length}</dd></dl>
    </Panel>
    <Panel title="Task sequence"><div className="task-list">{state.tasks.map((t, i) => <div key={t.task_id} className={i === state.current_task_index ? 'task active' : 'task'}><span className="task-index">{String(i + 1).padStart(2, '0')}</span><div><strong>{t.item}</strong><p>[{t.pickup.join(', ')}] <ArrowRight size={11}/> [{t.dropoff.join(', ')}]</p></div><Status tone={t.status === 'completed' ? 'good' : 'neutral'}>{t.status}</Status></div>)}</div></Panel>
    <Panel title="Recorded controller"><div className="recorded-controller"><strong>{controllerNames[episode.controller.effective_controller] ?? episode.controller.effective_controller}</strong><p>Used by this record · fallback {episode.controller.fallback_occurred ? 'reported' : 'none'}</p><details><summary>Technical provenance</summary><dl className="details"><dt>Requested</dt><dd>{episode.controller.requested_controller}</dd><dt>Observation</dt><dd className="break-all">{episode.controller.observation_schema}</dd><dt>Scenario</dt><dd className="mono break-all">{episode.scenario_id}</dd></dl></details></div><div className="mini-events"><strong>Recent controller events</strong>{episode.trajectory.slice(Math.max(0, cursor - 3), cursor).map(s => <p key={s.step}><span className="mono">{s.step.toString().padStart(2, '0')} · {actions[s.action]}</span><span>{s.collision ? 'Collision attempt' : s.recovery ? s.recovery.reason : `Reward ${number(s.reward, 2)}`}</span></p>)}{cursor === 0 && <p>No action at this viewed frame.</p>}</div></Panel>
  </div>
}
export default function MissionControl() {
  const session = useSession();const catalog = useCatalog();const profiles = useProfiles();const health = useHealth()
  const [mode, setMode] = useState('development');const [scenario, setScenario] = useState(0);const [controller, setController] = useState<Controller>('astar')
  const [command, setCommand] = useState('Move item A from Storage A to Assembly B');const [seed, setSeed] = useState(0);const [budget, setBudget] = useState(200)
  const [profileIndex, setProfileIndex] = useState(0);const [scenarioSeed, setScenarioSeed] = useState('');const [error, setError] = useState('')
  const [setupOpen, setSetupOpen] = useState(true)
  const profile = profiles.data?.profiles[profileIndex];const compatible = profile ? profiles.data?.scenarios[String(profile.stage)] ?? [] : []
  const invalid = mode === 'command' ? !command.trim() || !Number.isInteger(seed) || seed < 0 || !Number.isInteger(budget) || budget < 1 || budget > 500 : mode === 'accepted' ? !profile?.available || !compatible.length : !catalog.data
  async function start() {
    setError('')
    try { await session.execute(() => mode === 'industrial' ? api.demo() : mode === 'command' ? api.command(command, seed, budget) : mode === 'accepted' && profile ? api.curriculum(profile.stage, profile.training_seed, Number(scenarioSeed || compatible[0]?.seed)) : api.planning(scenario, controller));setSetupOpen(false) }
    catch (e) { setError(e instanceof Error ? e.message : 'Mission could not start') }
  }
  return <div className="mission-workspace">
    <Panel title="Next mission configuration" aside={<div className="setup-context"><span>Selected: {mode === 'industrial' ? 'Saved A* demonstration' : mode === 'accepted' ? 'PPO · compatible curriculum' : mode === 'command' ? 'Classical A* · instruction' : controllerNames[controller]}</span>{session.mission && <Button onClick={() => setSetupOpen(!setupOpen)} aria-expanded={setupOpen}>{setupOpen ? 'Collapse setup' : 'Edit next configuration'}</Button>}</div>} className="setup-panel">
      {setupOpen && <><div className="mission-setup">
        <Field label="Mission source"><select value={mode} onChange={e => { setMode(e.target.value);setError('') }}><option value="development">Planning development bank</option><option value="industrial">Industrial16x16 recorded demonstration</option><option value="command">Instruction mission · A*</option><option value="accepted">Accepted PPO · Stage1/2</option></select></Field>
        {mode === 'development' && <><Field label="Scenario"><select value={scenario} onChange={e => setScenario(Number(e.target.value))}>{catalog.data?.scenarios.map(s => <option key={s.index} value={s.index}>{String(s.index).padStart(2, '0')} · {s.group.replaceAll('_', ' ')} · {s.budget} steps</option>)}</select></Field><Field label="Controller"><select value={controller} onChange={e => setController(e.target.value as Controller)}>{catalog.data?.controllers.map(c => <option key={c} value={c}>{controllerNames[c]}</option>)}</select></Field></>}
        {mode === 'industrial' && <><Field label="Demonstration controller"><select disabled title="Only A* is compatible; this loads an existing canonical record"><option>Classical A* only</option></select></Field><p className="fine">16x16 / four ordered tasks / canonical temporary obstacles. Saved execution, separate from benchmark evidence. No neural or MPC support, scalability or physical-robot claim.</p></>}
        {mode === 'command' && <><Field label="Instruction"><input value={command} maxLength={1000} onChange={e => setCommand(e.target.value)}/></Field><div className="flex gap-2"><Field label="Scenario seed"><input type="number" min="0" max={2147483647} value={seed} onChange={e => setSeed(Number(e.target.value))}/></Field><Field label="Step budget"><input type="number" min="1" max="500" value={budget} onChange={e => setBudget(Number(e.target.value))}/></Field></div></>}
        {mode === 'accepted' && <><Field label="Accepted profile"><select value={profileIndex} onChange={e => { setProfileIndex(Number(e.target.value));setScenarioSeed('') }}>{profiles.data?.profiles.map((p, i) => <option key={p.checkpoint_sha256} value={i}>Stage{p.stage} · {p.experiment} · seed{p.training_seed}{p.available ? '' : ' · unavailable'}</option>)}</select></Field><Field label="Compatible scenario"><select value={scenarioSeed || compatible[0]?.seed || ''} onChange={e => setScenarioSeed(e.target.value)}>{compatible.map(s => <option key={s.seed} value={s.seed}>{s.scenario_id}</option>)}</select></Field></>}
        <Button variant="primary" disabled={session.busy || invalid || !health.isSuccess} onClick={start}><Play size={14}/>{session.busy ? 'Executing…' : mode === 'industrial' ? 'Load demonstration' : 'Start mission'}</Button>
      </div>
      <p className="fine inset">{mode === 'accepted' ? 'Accepted only on the frozen compatible curriculum. Missing checkpoints fail explicitly; no fallback.' : mode === 'command' ? 'A* executes parsed tasks through the existing canonical instruction service. Maximum500 steps in this interface.' : 'A* is the operational default. MPC variants are development references / experiments; probabilistic decision-value gate failed.'}</p>
      </>}
    </Panel>
    {catalog.isError && <Notice error>Scenario catalog unavailable. Reconnect the backend and retry.</Notice>}
    {profiles.isError && mode === 'accepted' && <Notice error>Accepted controller catalog unavailable.</Notice>}
    {error && <Notice error>{error}</Notice>}
    {!session.mission ? <Panel title="Mission viewport"><Empty title="Ready for a canonical mission">Choose a scenario and controller, then start a mission. Recorded states will appear here after backend execution.</Empty></Panel> : <>
      <div className="section-context"><Status tone="neutral">Recorded playback</Status><span className="record-identity" title={session.mission.episode_result.scenario_id}>{session.mission.episode_result.scenario_id}</span><Status tone={session.mission.episode_result.success ? 'good' : 'warning'}>Final outcome: {session.mission.episode_result.success ? 'success' : session.mission.episode_result.termination_reason}</Status></div>
      <div className="workspace-grid"><Panel title="Simulation viewport" className="viewport-panel" aside={<span className="fine">Canonical state · no frontend physics</span>}><Viewport state={stateAt(session.mission.episode_result, session.cursor)} episode={session.mission.episode_result} cursor={session.cursor}/><PlaybackControls/></Panel><MissionInspector episode={session.mission.episode_result} cursor={session.cursor}/></div>
    </>}
  </div>
}
