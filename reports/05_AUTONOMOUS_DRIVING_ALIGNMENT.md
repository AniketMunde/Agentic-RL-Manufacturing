# 5. Autonomous driving alignment, simulation and safety

## 5.1 A modern driving stack: conceptual architecture

Driving starts with uncertain measurements, not a perfectly labeled grid. Cameras give texture, semantics and image geometry; LiDAR provides sampled 3D range geometry; radar provides range and radial velocity with different resolution/noise characteristics. No single modality is sufficient in every condition. Sensor fusion requires extrinsic/intrinsic calibration, synchronized timestamps, coordinate transforms and uncertainty-aware association. This repository has none of these sensor or calibration layers.

Perception detects vehicles, pedestrians, road boundaries, lanes, signals and obstacles. Tracking associates detections over time and estimates velocities, headings and uncertainty. Localization combines vehicle motion, inertial/GNSS information and map/scene matching to estimate ego pose. Mapping represents drivable space, connectivity, lane topology and rules. Occupancy can represent free/occupied/unknown space with probabilities; a binary blocked-cell mask is only a much simpler analogue.

Prediction estimates other agents' possible future motion conditioned on history, context and potentially ego actions. Several futures can be plausible: a pedestrian may wait or cross. Route planning selects a road/lane-level journey. Behavior planning chooses maneuvers such as yield, follow, merge or stop. Motion planning turns those decisions into collision-avoiding, dynamically feasible trajectories. Trajectory generation assigns positions/headings/speeds over time. Vehicle control tracks the trajectory with steering, throttle and braking while respecting actuator and stability limits.

Safety monitoring checks constraints and operating conditions independently of nominal objectives, detects degraded sensing or distribution shift, and can invoke emergency braking or minimum-risk behavior. Closed-loop evaluation feeds the chosen actions back into simulation so that altered ego behavior changes subsequent observations/interactions. Evaluating prediction alone on logged data cannot establish the safety of a controller's resulting trajectories.

```mermaid
flowchart LR
  S[Camera LiDAR radar IMU GNSS] --> F[Calibration synchronization fusion]
  F --> P[Perception and tracking]
  F --> L[Localization]
  L --> M[Map and route context]
  P --> O[Occupancy and actor state]
  O --> PR[Multimodal behavior prediction]
  M --> B[Behavior planning]
  PR --> B
  B --> T[Motion and trajectory planning]
  T --> C[Steering and acceleration control]
  C --> W[Vehicle and interacting world]
  W --> S
  O --> SAFE[Runtime safety monitor]
  T --> SAFE
  SAFE --> C
```

This is a conceptual decomposition, not a description of BMW's internal implementation or a claim that every deployed stack uses these exact modules. A public research example integrating tasks around planning is *Planning-oriented Autonomous Driving* (UniAD; Hu et al., 2023 publication, 2022 preprint), [official paper record](https://arxiv.org/abs/2212.10156). Report 06 supplies verified paper metadata and relevance.

## 5.2 Modular versus end-to-end learning

Modular systems pass explicit representations between perception, prediction, planning and control, enabling local debugging and clear contracts. Errors and distribution assumptions can accumulate across interfaces. End-to-end learned systems optimize larger parts of the sensor-to-action or sensor-to-trajectory mapping jointly, sometimes retaining interpretable intermediate supervision and an external safety/controller layer. 'End-to-end' does not mean maps, rules, prediction, auxiliary losses or monitoring are necessarily absent.

Imitation learning fits expert actions or trajectories. RL optimizes a sequential objective through interaction or suitable offline methods. A learned world model predicts future state/observations, enabling action evaluation, synthetic data, policy training in imagination or uncertainty estimates. A VLA policy conditions actions on vision and language; it need not model future dynamics. These mechanisms can coexist, but each requires evidence of its own inputs, outputs and training objective. A* remains relevant for discrete route/path search, while continuous motion planning and control require dynamics and time.

## 5.3 Manufacturing-to-driving mapping with limits

| Current element | Driving analogue and genuinely transferable idea | Required redesign, extra information and missing constraints |
| --- | --- | --- |
| Virtual robot | Ego agent, action-state feedback | Finite vehicle footprint, heading, velocity, dynamics, braking capability |
| Factory grid | Occupancy/map discretization | Metric scale, road topology, unknown space, localization error and temporal occupancy |
| Static obstacles | Infrastructure/boundaries | Road geometry, curbs, lane legality, traversability and collision geometry |
| Dynamic blocked cells | Changing occupancy | Other actors need velocity, acceleration, intent, interaction and multimodal motion; blocks merely appear/expire |
| Pickup/dropoff | Goal-directed navigation | Route/goal region, mission semantics, lawful stopping; no literal transfer of automatic pickup |
| PPO navigation policy | Observation-to-action controller | Rebuild observation/action schema and network; present checkpoint is not transferable vehicle control |
| A* planner | Graph search for routes or discretized paths | Vehicle feasibility, time, actor predictions and traffic rules; grid shortest path is insufficient |
| Planner component | High-level behavior interface | Must ground instructions, represent road context and choose maneuvers; current regex does none of this |
| Executor | Closed-loop motion execution abstraction | Time-indexed trajectories, controller feedback, latency, actuator constraints |
| Evaluator | Performance monitoring interface | Live safety checks, exposure normalization, rule/comfort/near-miss metrics; current means are post hoc |
| Recovery | Replanning/fallback concept | Preserve task/state, diagnose failure, minimum-risk action; fresh random reset is not road recovery |
| Environment state | Scene state representation | Tracked actors, uncertainty, signal state, map/pose alignment, sensor history |
| Episode reward | Sequential objective design | Separate safety constraints and progress/comfort metrics; scalar penalty is inadequate assurance |
| Task priority | Maneuver/mission priority analogy | Right-of-way is a rule/interaction relation, not a random integer sort |

The strongest transfer is the experimental loop: define state/actions/rewards, compare policies with classical planning, inspect failures and evaluate closed-loop effects. The geometric and behavioral realism must be rebuilt. The current project is a foundational simulation exercise with indirect domain relevance, not a miniature validated autonomous driving stack.

## 5.4 Safety beyond grid collisions

A car cannot stop instantaneously, move sideways one cell or reverse heading without dynamics. Safe behavior includes obeying signals/right-of-way, maintaining following distance, anticipating occlusions and other agents' responses, bounding acceleration/steering and preserving options for emergency stopping. A trajectory with no collision can still run a red light, tailgate, leave the road or be unacceptably uncomfortable.

For straight-line closing motion, `TTC = gap / closing_speed` when closing_speed>0 is a simple warning metric; it is undefined/infinite for non-closing motion and misses curved crossing interactions. A rough braking-distance model is `d_stop = v*t_reaction + v^2/(2*b)` for assumed deceleration b>0. This depends on friction, delay and relative motion; it is not a universal safety law. Longitudinal jerk is `j=da/dt`; high jerk can harm comfort even below acceleration limits. Trajectory footprint intersection over time, signal violations, time headway, minimum distance and emergency-intervention counts should complement collision rate.

A safety envelope restricts actions/trajectories to an allowed region under explicit modeling assumptions. A runtime monitor can reject actions predicted to violate bounds and trigger braking, but its guarantee is only as good as sensing, modeling, compute latency and feasibility assumptions. Out-of-distribution detection and ensemble disagreement are indicators, not proof that the true hazard is known. A minimum-risk response may be a controlled stop in a suitable location, not simply freezing in a traffic lane.

The [ISO 26262 series](https://www.iso.org/publication/PUB200262.html) concerns functional safety of road-vehicle E/E systems and a safety lifecycle addressing malfunction-related hazards, requirements, verification and configuration discipline. [ISO 21448:2022 (SOTIF)](https://www.iso.org/standard/77490.html/) addresses unreasonable risk from insufficiencies in intended functionality/specification/performance, including relevant perception limitations and foreseeable misuse. These are conceptual summaries of public descriptions, not standards-compliance assessments or substitutes for the full standards.

Simulation success does not establish roadworthiness, a safety case, regulatory approval or compliance with either standard. The present project has no automotive hazard analysis, safety requirements traceability, validated sensor/dynamics models or operational-design-domain evidence. A research prototype can reasonably study constraint monitors, calibrated collision forecasts, emergency policies, uncertainty-triggered replanning, risk-progress tradeoffs and scenario coverage while stating its assumptions.

## 5.5 Six-stage simulation roadmap

**Stage 1 - validate the grid.** Freeze scenes and code versions; fix task grounding, observability, baseline entry-point inconsistency and provenance; reproduce the existing weak policy as a documented negative result. Deliver a shared rollout engine and equal-information baselines. Do not carry ambiguous observations into a new simulator unnoticed.

**Stage 2 - driving-inspired discrete scenes.** Add road/lane/intersection geometry, heading, velocity, traffic lights, explicit other vehicles/pedestrians and lawful maneuvers. Start with scripted traffic, not learned opponents. Separate world state from policy observations; preserve an oracle view for diagnostics. This is a proposed task, not functionality already present.

**Stage 3 - continuous vehicle dynamics.** A simple rear-axle kinematic bicycle has state `(x,y,psi,v)`, control `(a,delta)` and wheelbase L:

\[
\dot x=v\cos\psi,\quad \dot y=v\sin\psi,\quad
\dot\psi=\frac{v}{L}\tan\delta,\quad \dot v=a.
\]

Steering delta changes curvature; heading psi determines travel direction; acceleration a changes speed. Turning radius is `L/tan(delta)` for nonzero steering in this simplified model. Integrate at fixed small dt, bound speed/acceleration/steering and steering rate, include a rectangular footprint and swept collisions. Rear-axle and center-of-mass bicycle variants differ; state the reference point rather than mixing formulas. This low-speed kinematic approximation omits tire slip, lateral dynamics, road friction and high-speed stability. HighwayEnv documents a kinematic bicycle implementation and its assumptions in its [official dynamics guide](https://highway-env.farama.org/dynamics/vehicle/kinematics/).

**Stage 4 - action-conditioned model.** Learn next state/occupancy/reward from collected trajectories; first validate against analytic dynamics and persistence. Use compact states rather than photorealistic video. Include stochastic/hidden actor behavior only after deterministic behavior is understood.

**Stage 5 - closed-loop prediction and planning.** Evaluate short candidate sequences, impose known constraints, execute one action and replan from actual observations. Measure both predictive calibration and resulting behavior; compare model-based planning with an oracle using exactly known dynamics.

**Stage 6 - established simulators.** Choose one platform based on research need, not visual realism alone. Migration is optional; hardware is unnecessary for a well-defined simulation study. Reuse scenario/evaluation schemas, metric logic and controller interfaces. Replace the grid environment, waypoint action mapping, observation visualization and trained checkpoint. Retraining would be a future authorized experiment.

## 5.6 Simulator comparison verified against official sources

Compatibility was checked online on 29 November 2026; no simulator was installed or benchmarked. Resource estimates below are qualitative engineering judgments for small scenarios, not measurements on the user's laptop. Windows installation must be smoke-tested with a pinned release and matching Python wheels.

| Platform | Compute / installation / Windows | Fidelity, traffic, sensors and world-model use | License and recommendation |
| --- | --- | --- | --- |
| HighwayEnv | CPU-oriented small scenarios; pip installation. Official repository says Linux/macOS primary, Windows best effort | Kinematic tactical driving and scripted traffic; state/occupancy or rendered observations; good small transition datasets, limited sensor realism | MIT. Best first driving migration for laptop-scale state-based work. [Install](https://highway-env.farama.org/installation/), [platform policy](https://github.com/Farama-Foundation/HighwayEnv), [license](https://github.com/Farama-Foundation/HighwayEnv/blob/main/LICENSE) |
| CommonRoad | CPU planning/scenario tools; IO pip package; compiled dependencies and individual tools may require extra setup. No blanket Windows guarantee was verified | Scenario descriptions, road networks, dynamic obstacles, vehicle models and goals; not by itself a photorealistic closed-loop sensor simulator. Useful reproducible planning/trajectory experiments | CommonRoad-IO BSD-3-Clause; other tools/datasets have separate terms. Prefer selected IO/vehicle-model tools over installing every package. [Official tools](https://commonroad.in.tum.de/getting-started), [IO README](https://github.com/CommonRoad/commonroad-io/blob/develop/README.md), [license](https://github.com/CommonRoad/commonroad-io/blob/develop/LICENSE.txt) |
| SUMO | CPU traffic simulation; official 64-bit Windows installer and ZIP; moderate network/TraCI setup | Microscopic traffic, signals, car-following/lane changes and pedestrians; good interaction/scenario generation, not a native camera/LiDAR photorealistic engine | EPL-2.0 core; extras/dependencies may have other terms including GPL. Useful once traffic interaction is the research question. [Downloads](https://sumo.dlr.de/docs/Downloads.php), [traffic scope](https://sumo.dlr.de/docs/FAQ.html), [licenses](https://sumo.dlr.de/docs/Libraries_Licenses.html) |
| MetaDrive | Lightweight relative to photorealistic simulators; official repository supports Windows/Linux/macOS. Clone/install plus assets; headless state/top-down modes reduce rendering needs | Procedural roads, traffic, lidar-like state and rendered sensors; good generalization studies. RGB rendering/advanced GPU pipelines add drivers and compute requirements | Apache-2.0 code; verify dataset/assets separately. A later option after state-based experiments work. [Repository](https://github.com/metadriverse/metadrive), [install](https://metadrive-simulator.readthedocs.io/en/latest/install.html), [license](https://github.com/metadriverse/metadrive/blob/main/LICENSE.txt) |
| CARLA | Current 1.0/UE5 guide requires Windows 11 or Ubuntu 22.04/24.04; recommends RTX 3000-series or better, >=16GB VRAM, ~225GB disk. Planning-only `-nullrhi` can omit rendering | Rich vehicle/traffic/sensor simulation; valuable later sensor/world-model evaluation but expensive image datasets/training. Null rendering is not a camera experiment | MIT code; assets/dependencies have separate terms. Defer for a normal laptop. [Current quickstart](https://carla-ue5.readthedocs.io/en/latest/start_quickstart/), [code license](https://github.com/carla-simulator/carla/blob/ue5-dev/LICENSE) |

CARLA's older UE4 quickstart still advertises much lighter requirements and inconsistent package examples; its landing page explicitly redirects users to 1.0. Do not combine old resource numbers with current UE5 installation guidance. Similarly, MetaDrive's advanced CUDA section contains mixed-version examples; use a tested pinned configuration rather than copying every optional command. CommonRoad documentation endpoints partly failed to fetch; the official repository and getting-started page supplied the verified information, while full Windows compatibility remains unresolved.

For a normal laptop, the defensible priority is repaired grid -> compact state-based dynamics/planning -> small HighwayEnv or selected CommonRoad scenarios. A few tens of thousands of state transitions are a reasonable initial pilot scale, subject to timing, storage and coverage checks. A 14B video/action model is a literature reference, not a practical required first experiment. No cloud GPU, physical robot or vehicle is needed for the proposed first study.
