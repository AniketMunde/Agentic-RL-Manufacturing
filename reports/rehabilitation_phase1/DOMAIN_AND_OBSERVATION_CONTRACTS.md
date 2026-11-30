# Domain and observation contracts

## Typed domain objects

`src/domain.py` defines dataclasses and enums with constructor validation:

| Object | Required semantics and invariants |
| --- | --- |
| Task | Nonempty task/item identities; integer coordinates; distinct pickup/dropoff; priority 1..3; pending/picked/completed |
| TaskPlan | Nonempty plan identity and original command; nonempty ordered tasks; unique IDs; fresh tasks pending |
| Scenario | Identity/mission, rectangular dimensions >=2, initial robot, static obstacles, tasks, budget, seed, role, observation mode, exogenous schedule and operating mode |
| EnvironmentState | Exact scenario fingerprint; robot, topology, dynamic expiry, task progress and clocks; effective execution budget; serializable snapshot |
| ControllerAction | IntEnum 0 up, 1 down, 2 left, 3 right, 4 stay; booleans/invalid actions rejected at execution boundaries |
| ExecutionContext | Per-run counters, component totals, trajectory, recovery decisions and controller changes |
| StepRecord | Action/controller, before/after states, exact reward terms, collision, cumulative cost, boundary flags and recovery event |
| EpisodeResult | Mission/scenario/role/seed, complete costs, success/failure reason, final state, trajectory and controller provenance; totals checked against records |
| RecoveryDecision | Bounded explicit action/reason/attempt/step; positive wait duration; no hidden restart |
| ControllerMetadata | Requested/effective controller, schema, configuration, checkpoint identity and explicit fallback/reason; unequal controllers require fallback disclosure |

Static topology must connect the initial robot to every task endpoint. Obstacles
cannot overlap robot/endpoints or leave coordinates outside the grid. Generation
uses bounded attempts and errors rather than nonterminating rejection loops. Task
order is fixed by the validated plan; parser-generated plans sort descending
priority with stable order for ties. Priority is not a learned scheduling action
and reward is not priority weighted. Robot-at-pickup is valid and processed by stay.

Scenario operating modes are `instruction` (command and grounded plan), `benchmark`
(explicitly random generated tasks), and `explicit` (direct provided scenario).
Unknown locations or malformed instructions never become benchmark tasks. Locations
are externally configured in `config.yaml`; all are validated against grid bounds.
Task IDs are unique within the mission; mission identity scopes reuse across runs.

## Observation v2

Schema names: `manufacturing_observation_v2_full` and
`manufacturing_observation_v2_partial`. Every tensor has **float32 dtype, [0,1]
bounds**. Rows/columns are normalized by rows-1/cols-1, priorities by 3 and times by
the nominal scenario horizon H. N tasks and H are fixed for a policy's input contract.

| Dict key | Shape | Features |
| --- | --- | --- |
| grid | (rows, cols, 8) | Eight channels listed below |
| tasks | (N, 9) | Pickup row/col, dropoff row/col, priority, one-hot pending/picked/completed, active flag; row order is execution order |
| context | (8,) | Carrying, delivered fraction, remaining effective budget/H, active priority/3, active index/N, elapsed steps/H, full-mode flag, remaining deliveries/N |
| schedule | (H, 4) | One row per action index: future birth indicator, normalized row/col, lifetime/H; past rows zero |

Grid channel order:

0. Static occupancy.
1. Current dynamic occupancy.
2. Remaining future blocked actions divided by H (zero in partial mode).
3. Robot position, exactly one cell.
4. Active pickup, even while carrying.
5. Active dropoff, including before pickup.
6. Unambiguous active navigation target: pickup while pending, dropoff while picked.
7. Union of pending pickups; task rows retain identities/order/status despite overlaps.

Terminal state has no active goal. A nonterminal controller observation with no
active target or multiple targets is an explicit error. Labels/item text are logged
in typed mission/state records; they do not affect grid transitions and need not be
neural features. Callback/trajectory records distinguish pickups from deliveries.

Full mode exposes all decision-relevant task state, timers, effective time budget
and fixed future event schedule to **all** controllers. This is intentionally a
schedule-aware deterministic benchmark, more informative than normal unknown-future
navigation. A* uses current occupancy, known expiry and next-action births from this
public observation; it does not read a hidden task pointer. No oracle controller is
implemented. Future experiments must not call this a learned predictive advantage.

Partial mode retains active goal/task information but masks timers and the schedule
to zero, with its mode flag set to zero. It is deliberately partially observable.
Tests show old hidden-goal states now differ, full timer states differ, and partial
timer states can remain equal. No assertion of full observability is made for it.

## Dynamics, clocks and replay

One birth trial per global step is predrawn with NumPy's seeded Generator before
execution. Cell choices use all non-static cells and do not depend on subsequent
robot/task behavior. Scenario records include exact indexed events and semantics.
At action k, expired entries are removed, events for k are applied, then motion and
task interactions occur. Birth at k with lifetime L blocks entry on actions
k..k+L-1 inclusive. Rebirth takes maximum expiry. At an observation after the final
blocked action, occupancy may be one with zero remaining future actions; it expires
before the next action. These conventions are tested directly.

An exogenous birth can occur beneath the robot or at a goal. Staying/egress from a
newly occupied robot cell is allowed; entering blocked cells is rejected. UI stacks
markers (e.g. X R) so a block beneath a robot is not hidden. This is a documented
benchmark convention, not a physical vehicle collision model. Equal action indices
produce equal occupancy schedules even when policies visit different positions.

Raw Gymnasium reset returns `(obs, info)` and step returns five values. Stepping
before reset/after done is rejected. Successful delivery of all tasks terminates;
reaching the effective budget without success truncates. A runner-imposed shorter
budget is encoded in context and state without changing tensor dimensions and is
reported as `runner_budget`; the nominal limit is `environment_budget`. Deterministic
recovery does not extend either. SB3 VecEnv/Monitor uses its own documented reset/
step interface; the training-forward contract test exercises it without learning.

Snapshots carry a scenario SHA-256, preventing restoration into a same-named but
different schedule/topology/mission. States serialize and restore to identical
continuations. The scenario itself remains immutable in execution; environment task
records are copied before status changes. All explicit scenarios are revalidated.

## Reward v1 retained, component by component

`reward = time + collision + pickup + delivery`, exactly:

| Component | Value/event |
| --- | --- |
| time | -.1 on every actual step, including waits and recovery |
| collision | -5 on a rejected movement/boundary attempt |
| pickup | +1 for the active pending task at its pickup |
| delivery | +10 for active picked task at dropoff |

Each step and episode records the four terms. There is no recovery bonus, dense
distance bonus or priority reward. Tests verify -.1/-5.1/.9/9.9 events and exact
episode sums, including recovery collisions/waits. No new reward configuration was
accepted. Waiting remains cheaper than repeatedly colliding: eliminating information/
integration defects does not prove PPO will explore or solve tasks. A reward revision
requires a separately versioned hypothesis and controlled Phase 2 experiments; no
reward tuning or training was performed here.

## Checkpoint compatibility

Old weights lack the v2 manifest and are rejected **before deserialization**. A future
checkpoint must have a matching `.manifest.json` with SHA-256 and the complete
`observation_contract()` dictionary; loaded Gymnasium spaces must also match. No v2
trained checkpoint exists. Requesting PPO errors unless an explicit reported A*
fallback is authorized. New training uses MultiInputPolicy construction, not the
old four-channel MlpPolicy. The test constructs random initial weights and checks a
forward pass/zero training timesteps only; it is not a successful navigation model.
