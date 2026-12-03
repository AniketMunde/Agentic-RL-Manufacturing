import { describe, it, expect } from 'vitest'
import { clampFrame, isCarrying, movementAt, occupancyColor, sceneModel, stateAt } from '../src/model'
import { safeMessage } from '../src/api'
import type { Episode, State } from '../src/types'
// Small synthetic unit fixtures; browser tests compare against real HTTP trajectories.
const state: State = { scenario_id: 'unit', mission_id: 'unit', grid_shape: [6, 6], robot_pos: [2, 3], static_obstacles: [[1, 1]], dynamic_blocks: [[3, 4, 9]], tasks: [{ task_id: 't', item: 'test', pickup: [2, 3], dropoff: [5, 5], priority: 1, status: 'picked' }], current_task_index: 0, step_count: 0, max_steps: 20 }
describe('canonical playback projection', () => {
  it('uses the exact recorded state references, without simulating or mutating', () => {
    const after = { ...state, robot_pos: [2, 4], step_count: 1 } as State
    const episode = { trajectory: [{ state_before: state, state_after: after }], final_state: after } as Episode
    expect(stateAt(episode, -4)).toBe(state);expect(stateAt(episode, 1)).toBe(after);expect(stateAt(episode, 999)).toBe(after)
    expect(state.robot_pos).toEqual([2, 3]);expect(clampFrame(2.9, 8)).toBe(2)
  })
  it('exposes identical cell geometry to both renderers, excludes hidden expiry from display model', () => {
    expect(sceneModel(state)).toEqual({ shape: [6, 6], robot: [2, 3], static: [[1, 1]], dynamic: [[3, 4]], tasks: state.tasks, target: [5, 5], step: 0 })
    expect(sceneModel({ ...state, current_task_index: 1 }).target).toBeUndefined()
  })
  it('redacts private resource paths from request errors', () => {
    expect(safeMessage('Missing C:\\Users\\private\\model.zip')).toBe('Missing [local resource]')
    expect(safeMessage('Missing /home/private/model.zip')).toBe('Missing [local resource]')
  })
  it('only derives direction from actual displacement, including stationary/collision steps', () => {
    const first = { state_before: state, state_after: { ...state, robot_pos: [2, 4] } }
    const stay = { state_before: first.state_after, state_after: first.state_after }
    const episode = { trajectory: [first, stay] } as Episode
    expect(movementAt(episode, 0)).toBeNull();expect(movementAt(undefined)).toBeNull()
    expect(movementAt(episode, 2)).toEqual([0, 1]);expect(movementAt({ trajectory: [stay] } as Episode, 1)).toBeNull()
  })
  it('shows a payload only when a canonical task is picked', () => {
    expect(isCarrying(state)).toBe(true)
    expect(isCarrying({ ...state, tasks: state.tasks.map(t => ({ ...t, status: 'pending' })) })).toBe(false)
    expect(isCarrying({ ...state, tasks: state.tasks.map(t => ({ ...t, status: 'completed' })) })).toBe(false)
  })
  it('uses the exact heatmap legend stops without altering probabilities', () => {
    expect(occupancyColor(0)).toBe('rgb(245,248,252)');expect(occupancyColor(.5)).toBe('rgb(114,162,202)')
    expect(occupancyColor(1)).toBe('rgb(23,61,96)');expect(occupancyColor(-1)).toBe(occupancyColor(0))
  })
})
