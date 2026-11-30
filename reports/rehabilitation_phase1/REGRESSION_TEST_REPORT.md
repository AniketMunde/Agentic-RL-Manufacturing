# Regression test report

## Observed commands and outcomes

Before source changes, `tools/reproduce_defects.py` ran all six original tests and
eight targeted probes into this new report directory. The original six passed,
while probes reproduced ignored instructions, observation aliasing, empty-path and
zero-retry exceptions, stale waypoints, omitted vector statistics, actual HTTP
controller mislabeling/zero-count acceptance, and pinned checkpoint incompatibility.
The parent PowerShell command reported a nonzero shell status alongside native warning
stderr; its Python output completed and recorded `pytest_exit=0`. No old evidence
was rewritten. `before_pytest.xml` and `original_defects.json` are authoritative.

Focused new contract/environment check: 42 passed. First complete suite: 90 passed,
one failure due to an incorrectly specified blocked-goal test fixture. It was
replaced by an intermediate-waypoint blockage case; no controller behavior was
weakened. The next complete suite passed 91 tests. After further contract checks,
the subsequent suite passed 101. Final current-source suite:

```powershell
& '[LOCAL_USER_PROFILE]\AppData\Local\Programs\Python\Python310\python.exe' -B -m pytest src/tests -q -p no:cacheprovider --junitxml=reports/rehabilitation_phase1/evidence/acceptance_suite.xml
```

**103 passed, 0 failed, 0 errors,
0 skipped; 19 warnings; 30.77 seconds.**
Stdout/stderr and JUnit XML are stored under evidence/acceptance_suite.*.
The original six test names remain, strengthened and updated for the deliberate
TaskPlan/Dict-observation contract break. No failing behavior was hidden by skipping
tests or retaining vacuous dictionary-key-only assertions.

## Behavioral coverage

| Regression / contract | Evidence tests |
| --- | --- |
| Command -> actual mission | instructions_determine_actual_different_missions; planner/orchestrator tests; real HTTP execution |
| Invalid inputs | parameterized task/scenario/config/command/action tests; HTTP count/controller/steps validation |
| Hidden active goal / timers / time | observation_eliminates_active_task_alias; full_timer_and_future_observable_partial_intentional; remaining_time; runner_limit |
| Pickup/delivery and exact rewards | explicit_injection_goal_and_reward_events; same_mission_recovery_preserves_progress_and_cost |
| Already at target / task overlap | already_at_pickup_and_overlapping_next_task |
| Unreachable / temporary blockage | structured_path_outcomes; unreachable_scenario_rejected; temporary_wait_costs_are_included |
| Static optimality | astar_bfs_reference_expanded: 150 seeded rectangular maps, no distance mismatch |
| Dynamic invalidation / repeated collisions | dynamic_path_revalidation_uses_actual_state; repeated_collisions_exhaust_bounded_recovery_with_all_costs |
| Zero budget / same-state recovery | zero_retry_aborts_without_reset_or_unbound_variable; one-reset progress/cost test |
| Common semantics | shared_controller_entry_points_identical; offline_api_and_service_identical_semantics |
| Provenance / fallback | incompatible_historical_checkpoint_rejected_before_load; explicit_mid_episode_fallback_is_reported; HTTP/dashboard fallback cases |
| Pairing / replay / split roles | scenario_pairing_and_explicit_evaluation_fallback; scenario_serialization_replay; state_restore; frozen bank fingerprints |
| Vector callback | all_slots_asynchronous_terminations; Monitor record handling; shape errors |
| Request isolation | concurrent API requests; invalid request then healthy request; injected internal 500 then healthy request |
| UI consistency | actual Streamlit AppTest mission matches backend; explicit PPO rejection/fallback; block-under-robot marker |
| Preservation | every original artifact/audit hash and every archive member |
| No training | PPO.learn forbidden fixture; training main refuses; untrained model remains at zero timesteps |

## HTTP and UI scopes

FastAPI TestClient cases exercise ASGI HTTP request/response routing, validation,
serialization and concurrent request isolation; these are not direct handler calls.
Separately, `tools/check_http_socket.py` started actual uvicorn over loopback TCP
and made six urllib HTTP requests (health plus five endpoint requests). Statuses:
health 200, plan 200, grounded run 200, invalid count 422, incompatible PPO 409,
authorized fallback 200. Server process was stopped after the check. Exact payloads/
responses/logs are retained in evidence/http_socket_results.json and uvicorn logs.

Streamlit checks execute its real script/widgets headlessly using AppTest. They
confirm shared execution results and fallback errors, with an additional renderer
test for overlapping block/robot markers. **No actual browser-based visual test was
performed**; headless tests are not presented as that evidence.

## ML and warnings

Small-fixture model forward tests and an additional exact-default-config diagnostic
construct a randomly initialized MultiInputPolicy, run one vector step, and leave
training timesteps at zero. The default has 4 environments and
218118 parameters. No checkpoint was saved or trained.
`pip check` returned 0 with no broken requirements; 87 closure packages
have no unsatisfied active requirements. Existing deprecations and generic SB3
array-shape/CNN warnings remain visible. No line/branch coverage percentage or
production/safety assurance is claimed.
