# 0. Executive summary and reading guide

Audit date: 29 November 2026 (Europe/Berlin). Local commit: `ab62bdaacfe5fe227d92769b406758b987884f82`. Scope: the supplied working tree, its four available commits, local ignored artifacts, and selected public research and official simulator documentation. The online repository has a README and five commits; the local checkout has no README. Remote documentation is assessed separately, without fetching or changing the checkout.

## 0.1 Central assessment

This is a small, understandable simulation and software integration project: a single robot in a randomized grid, a Stable-Baselines3 PPO controller, an A* baseline, and sequential Planner/Executor/Evaluator/Recovery wrappers. It is a useful foundation for discussing sequential decision-making and experimental failure. It does not currently demonstrate effective learned navigation, language-grounded task execution, a learned world model, multi-agent reinforcement learning, or autonomous driving capability.

The strongest interview presentation is an honest technical investigation: explain the implemented mechanisms, show why the current PPO policy fails, identify information and evaluation defects, and propose a controlled action-conditioned dynamics experiment. No claim of PPO outperforming A* is supported.

## 0.2 Principal evidence

| Finding | Evidence and implication |
| --- | --- |
| Language does not choose executed tasks | `src/agents/executor_agent.py:105-136` accepts but ignores `tasks`; `ManufacturingEnv.reset` generates random tasks. A controlled diagnostic gave identical tasks/results for two different parsed commands. |
| Observations are partially observable | `src/env/manufacturing_env.py:225-246` merges obstacle types, shows all pending pickups, hides active pickup identity, task priority/order, pending destinations and obstacle lifetimes. Equal observations produced rewards 0.9 and -0.1 for the same action in two states. |
| Original performance strongly favors A* | Existing 20-episode CSVs: PPO success 0%, reward -20, 200 steps; A* success 95%, reward 27.36, 45.9 steps. These were unpaired, unseeded samples. |
| Checkpoint failure reproduced | Loading with the declared older stack raises `ModuleNotFoundError: numpy._core.numeric`. Saved metadata identifies Python 3.13 / NumPy 2.4.4 / SB3 2.8.0 / Torch 2.12.0, unlike requirements. |
| Native checkpoint diagnostic also fails | Matching preinstalled runtime, seeds 0-19 and identical initial scenes: PPO success 0%, reward -120.75, 20.15 collisions/episode; A* success 100%, reward 28.775, 42.25 steps. This is a diagnostic, not a multi-training-seed benchmark. |
| Passing tests miss important failures | Six existing tests passed, zero failed/skipped. Targeted probes reproduced `compute_action` empty-path `IndexError`, zero-retry `UnboundLocalError`, first-environment-only reward logging and an incorrect API controller label. |
| Dashboard is a separate pipeline | `src/dashboard/dashboard.py:114-202` directly runs its own environment/controller loop, without Executor, Orchestrator, Evaluator, Recovery or HTTP calls. |
| Recovery resets the problem | `src/agents/recovery_agent.py:62-69` repeats planning and executor reset; it does not repair the failed scene or condition on failure evidence. |
| No learned dynamics | Learned components are policy/value MLPs. Programmed simulator dynamics are not a learned transition model. |

## 0.3 Status vocabulary

**Implemented and verified** means code inspection plus a named executed check, within its scope. **Implemented but not independently verified** means a path exists but was not exercised, such as remote LLM planning. **Partially implemented** means some mechanism exists but its claimed end-to-end behavior is missing, such as planning to execution. **Documented but not implemented** applies to features in public documentation without a corresponding local path. **Proposed future functionality** applies to every world-model architecture and roadmap in this pack. These categories describe functionality; a reproduced defect is not a passed correctness test.

## 0.4 Read in this order

1. Reports 01-04 establish the repository facts, execution flow, mathematics and observed results.
2. Reports 05-08 build the driving connection, clarify World Action Model terminology and specify an unimplemented research extension.
3. Reports 09-10 provide spoken explanations and 75 interview questions with evidence/concept distinctions.
4. Reports 11-13 give timed plans, scored quality assessment, recommendations and a validation ledger.

`COMPLETE_TECHNICAL_REPORT.md` integrates these chapters. The full PDF is the printable technical reference; `BMW_INTERVIEW_STUDY_GUIDE.pdf` selects the interview and research-preparation material. Machine-readable evidence and repeatable diagnostics live in `reports/evidence/` and `reports/diagnostics/`.

## 0.5 Recommended next step

After approval for application changes, first establish an explicit scenario/task interface, observable active goal and a common seeded evaluator; repair both A* execution paths and expose the effective controller. Preserve the present baseline as a versioned artifact. Then collect transition data and test a compact action-conditioned model against an analytic dynamics baseline. More dashboard polish and an LLM are lower priorities.

No application source, existing result or checkpoint was modified. SHA-256 checks cover all 61 tracked files and seven local artifacts; all 68 are unchanged. No dependencies were installed and no models were trained. Remaining limits are documented: no external LLM call, no browser-based visual dashboard test, no HTTP TestClient test in the native runtime (missing `httpx`), no historical training reproduction, and no real-vehicle validation.
