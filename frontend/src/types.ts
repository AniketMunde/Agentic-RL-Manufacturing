export type Cell = [number, number]
export type Controller = 'astar' | 'greedy' | 'deterministic_mpc' | 'risk_neutral_mpc' | 'risk_aware_mpc'
export interface Task { task_id: string; item: string; pickup: Cell; dropoff: Cell; priority: number; status: 'pending' | 'picked' | 'completed' }
export interface State {
  scenario_id: string; mission_id: string; grid_shape: Cell; robot_pos: Cell;
  static_obstacles: Cell[]; dynamic_blocks: [number, number, number][]; tasks: Task[];
  current_task_index: number; step_count: number; max_steps: number; execution_budget?: number;
}
export interface Provenance {
  requested_controller: string; effective_controller: string; fallback_occurred: boolean;
  observation_schema: string; checkpoint_identity?: string | null; configuration: Record<string, unknown>;
}
export interface Step {
  step: number; action: number; controller: string; collision: boolean; reward: number; cumulative_reward: number;
  cumulative_collisions: number; state_before: State; state_after: State; recovery: { reason: string } | null;
}
export interface Episode {
  scenario_id: string; mission_id: string; seed: number; success: boolean; steps: number; collisions: number;
  reward: number; pickups: number; tasks_completed: number; total_tasks: number; termination_reason: string;
  controller: Provenance; trajectory: Step[]; final_state: State; reward_version: string;
}
export interface Candidate {
  sequence: number[]; objective: number; expected_external_and_terminal_cost?: number;
  collision_probability_horizon?: number | null; collision_probability_first_action?: number | null; predicted_modal_path?: Cell[];
}
export interface Decision extends Candidate {
  selected_action: number; planning_ms: number; occupancy_probabilities?: number[][][];
  predictor?: string; particle_count: number; candidates: Candidate[]; sampling_seed?: number;
}
export interface Mission {
  episode_result: Episode;
  planning?: { requested_controller: string; effective_controller: string; fallback_occurred: boolean; predictor_identity: string; decisions: Decision[] };
}
export interface Catalog { scenarios: { index: number; group: string; scenario_id: string; budget: number }[]; controllers: Controller[] }
export interface Profile { experiment: string; stage: number; training_seed: number; available: boolean; checkpoint_sha256: string; research_scope: string }
export interface ProductCatalog { profiles: Profile[]; scenarios: Record<string, { scenario_id: string; seed: number }[]>; scope: string }
export type Metric = 'success' | 'collisions' | 'latency' | 'reward' | 'position' | 'brier' | 'rewardError'
export interface EvidenceRow {
  method: string; status: string; split?: string; missions?: number; horizon?: number;
  success?: number; collisions?: number; latency?: number; reward?: number; position?: number; brier?: number; rewardError?: number;
}
export interface EvidenceGroup { id: string; title: string; scope: string; metrics: Metric[]; rows: EvidenceRow[]; protocol_sha256?: string; evidence_sha256?: string }
export interface Evidence { version: string; groups: EvidenceGroup[]; planning_accepted: boolean; benchmark_sha256: string; protocol_sha256: string; recommendation: string; limitations: string[] }
export interface RequestError { at: string; message: string }
