import type { Catalog, Controller, Evidence, Mission, ProductCatalog } from './types'

export class ApiError extends Error { constructor(public status: number, message: string) { super(message) } }
export function safeMessage(value: string) {
  return value.replace(/[A-Za-z]:[\\/][^\s"']+/g, '[local resource]').replace(/\/(Users|home)\/[^\s"']+/g, '[local resource]').slice(0, 400)
}
export async function request<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const boundedSignal = signal ? AbortSignal.any([signal, AbortSignal.timeout(60000)]) : AbortSignal.timeout(60000)
  const response = await fetch('/api' + path, { method: body === undefined ? 'GET' : 'POST', signal: boundedSignal,
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) })
  if (!response.ok) {
    const data: unknown = await response.json().catch(() => null)
    const detail = data && typeof data === 'object' && 'detail' in data ? data.detail : null
    throw new ApiError(response.status, safeMessage(typeof detail === 'string' ? detail : `Request failed (${response.status}). Check the selected controller and input.`))
  }
  return response.json() as Promise<T>
}
export const api = {
  health: (signal?: AbortSignal) => request<{ status: string; training_enabled: boolean }>('/health', undefined, signal),
  evidence: (signal?: AbortSignal) => request<Evidence>('/product/evidence', undefined, signal),
  catalog: (signal?: AbortSignal) => request<Catalog>('/planning/catalog', undefined, signal),
  profiles: (signal?: AbortSignal) => request<ProductCatalog>('/product/catalog', undefined, signal),
  demo: () => request<Mission>('/product/demo'),
  planning: (scenario_index: number, controller: Controller) => request<Mission>('/planning/run', { scenario_index, controller }),
  command: (command: string, seed: number, max_steps: number) => request<Mission>('/run_episode', { command, seed, max_steps, controller: 'astar', allow_fallback: false }),
  curriculum: (stage: number, training_seed: number, scenario_seed: number) => request<Mission>('/curriculum/run', { stage, training_seed, scenario_seed, controller: 'ppo' }),
}
