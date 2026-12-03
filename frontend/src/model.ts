import type { Cell, Episode, State } from './types'
export const actions = ['UP', 'DOWN', 'LEFT', 'RIGHT', 'STAY']
export const controllerNames: Record<string, string> = { astar: 'Classical A*', greedy: 'Greedy · diagnostic', deterministic_mpc: 'Deterministic MPC · reference', risk_neutral_mpc: 'Risk-neutral MPC · experimental', risk_aware_mpc: 'Risk-aware MPC · experimental' }
export const clampFrame = (cursor: number, length: number) => Math.min(length, Math.max(0, Math.floor(cursor)))
export function stateAt(episode: Episode, cursor: number): State {
  const frame = clampFrame(cursor, episode.trajectory.length)
  return frame === 0 ? episode.trajectory[0]?.state_before ?? episode.final_state : episode.trajectory[frame - 1].state_after
}
export function sceneModel(state: State) {
  const task = state.tasks[state.current_task_index]
  return { shape: state.grid_shape, robot: state.robot_pos, static: state.static_obstacles,
    dynamic: state.dynamic_blocks.map(([r, c]): Cell => [r, c]), tasks: state.tasks,
    target: task ? task.status === 'picked' ? task.dropoff : task.pickup : undefined, step: state.step_count }
}
export const sameCell = (a: Cell, b?: Cell) => !!b && a[0] === b[0] && a[1] === b[1]
// Canonical task status is the carrying contract; no new simulator state is inferred.
export const isCarrying = (state: State) => state.tasks.some(t => t.status === 'picked')
export function movementAt(episode: Episode | undefined, cursor = 0): Cell | null {
  if (!episode) return null
  for (let i = Math.min(cursor, episode.trajectory.length) - 1; i >= 0; i--) {
    const s = episode.trajectory[i];const dr = s.state_after.robot_pos[0] - s.state_before.robot_pos[0];const dc = s.state_after.robot_pos[1] - s.state_before.robot_pos[1]
    if (dr || dc) return [dr, dc]
  }
  return null
}
export const predictorName = (id?: string) => id === 'phase3b_empirical_age_hazard' ? 'Empirical age hazard' : id === 'public_partial_occupancy_persistence' ? 'Public occupancy persistence' : id || 'Unavailable'
export function occupancyColor(probability: number) {
  const stops = [[245, 248, 252], [189, 211, 231], [114, 162, 202], [59, 117, 165], [23, 61, 96]]
  const p = Math.min(1, Math.max(0, probability)) * 4;const i = Math.min(3, Math.floor(p));const t = p - i
  return `rgb(${stops[i].map((v, k) => Math.round(v + (stops[i + 1][k] - v) * t)).join(',')})`
}
export const number = (v: number | undefined | null, digits = 3) => v == null ? 'Unavailable' : v.toLocaleString(undefined, { maximumFractionDigits: digits })
