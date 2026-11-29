# 12. Limitations, quality assessment and priorities

## 12.1 Transparent scoring rubric

These are judgment scores of the **inspected repository before any proposed fixes**, not of the author's potential or these audit documents. Common anchors: **0** absent; **1-2** skeletal/unreliable; **3-4** functional pieces with major gaps; **5-6** coherent prototype with meaningful validation; **7-8** rigorous, reproducible and robust within scope; **9-10** exceptional mature evidence with strong external validation. Each category applies its own criterion below; scores are not a statistical measurement and are not averaged into a misleading overall grade.

| Dimension | Score / 10 | Criterion, evidence and reason |
| --- | --- | --- |
| Code quality | 4 | Readability/types/docstrings are useful, but duplicated loops, stale comments, unvalidated inputs and reproduced edge crashes limit correctness |
| Modularity | 5 | Distinct env/controller/utilities exist; direct private-state access and eager imports undermine substitutability |
| Architecture | 3 | End-to-end intent is clear, but plan grounding is absent, recovery resets and dashboard diverges |
| Test coverage quality | 2 | Six observed passing smoke tests; no semantic PPO/API/UI/failure coverage and vacuous parser assertion; no line percentage measured |
| Reproducibility | 2 | Package pins and old artifacts exist, but artifact versions disagree, seeds/splits/manifests are absent and outputs are ignored |
| Experimental rigor | 2 | Baseline and metrics are present; unpaired scenarios, privileged information and no repeated training seeds/intervals/ablations |
| Documentation accuracy | 2 | Extensive source docstrings and remote README intent, but no local README and important documented integration/capability mismatches |
| Error handling | 2 | Some import/config guards, but silent algorithm fallback, empty-path/zero-retry errors and no exception-safe flag restoration |
| Configuration management | 3 | Central YAML covers basics; UI hardcodes different values and several keys are ignored/not forwarded |
| Model management | 2 | Final serialized model exists; no provenance manifest, compatible lock, periodic/best snapshots or artifact registry |
| Deployment readiness | 1 | Demonstration API/UI only; shared mutable state, absent request limits/isolation and weak readiness checks |
| Research novelty | 1 | Existing methods assembled without an evidenced new algorithm/hypothesis study or validated learning advance |
| Robotics relevance | 3 | Goal navigation, collision events and task stages; no perception, dynamics, manipulation or middleware/hardware |
| Autonomous driving relevance | 2 | Transferable decision/evaluation concepts, but no driving geometry, actors, rules, controls or results |
| World-model relevance | 0 | No learned transition model, predictive training data/objective or predictive planner; future proposal is not existing evidence |

Portfolio quality: a useful demonstration scaffold if claims are corrected and critical behavior is explained. Research-prototype quality: currently insufficient for strong comparative learning claims, but small enough to repair and use for a controlled study. Production readiness: low; neither service robustness nor physical-system safety is established. Calling this production-grade or a completed World Action Model project would not be defensible.

## 12.2 Critical defects and first actions

| Priority | Issue and source | Impact | Proposed action / verification |
| --- | --- | --- | --- |
| Critical C1 | Ignored tasks, `executor_agent.py:105-136` | User intent disconnected from executed mission | Ground station/task IDs and inject validated scenarios; instruction-changing test |
| Critical C2 | Hidden active task/timers, `manufacturing_env.py:225-246` | Ambiguous policy problem and unequal baseline information | Explicit observation contract or intentional POMDP with memory; equal-observation tests |
| Critical C3 | `rule_based.py:79` empty pop | Backend/UI incremental control can crash at valid already-reached goal | Define empty/no-path semantics and consolidate controller; overlap task regression |
| Critical C4 | Checkpoint/requirements mismatch | PPO load fails under declared stack; API silently uses baseline | Artifact-native environment manifest and fail-visible compatibility check |
| High H1 | Unpaired evaluation and privileged A* | Unsupported causal performance claims | Frozen scenario bank, equal information, multi-seed controlled protocol |
| High H2 | Stale incremental path | Blocked path repeatedly consumed without feedback | Revalidate/clear after rejected motion; shared canonical runner |
| High H3 | Callback logs env zero only | Misleading training-curve coverage | Per-slot returns or Monitor; synthetic multi-slot termination test |
| High H4 | Retry new scene / zero budget error | Recovery claims inflated; valid config can crash | Preserve failed mission, return all attempts and validate budget |
| High H5 | API label/restoration/shared state | Controller identity may be wrong; concurrency/error risks | Store effective controller before execution; request-scoped state and finally restoration |
| High H6 | Weak policy without convergence evidence | Learned navigation claim unsupported | Diagnose observations, visitation/exploration/reward before future retraining |

These are proposed code actions requiring explicit approval under this task. No source correction was made during the audit. The immediate non-code recommendation is to revise interview claims and use the negative results accurately.

## 12.3 Medium-priority improvements

Validate grid capacity, task counts, probability/horizon ranges and request bounds; cap rejection sampling and classify unreachable missions. Consolidate config paths and pass actual LLM settings only when intentionally enabled. Add consistent success/truncation/exception reasons and original task IDs. Preserve rollout trajectories and pickup counts. Use structured model-load status in health/readiness and return effective controller in every result. Remove tracked bytecode through an approved change and define interpreter/packaging/CI conventions.

Replace mixed-unit comparison charts with separate metrics and uncertainty, log per-seed results, snapshot model/config/data versions and save outputs to unique runs. Add same-task recovery metrics including all cost. Address planner JSON schema/type validation and network error handling if that optional path is ever used. None of these requires a new LLM framework.

## 12.4 Optional enhancements

After correctness and a meaningful research question, consider recurrent policy baselines, imitation initialization, learned occupancy residuals, constrained sampling-based planning, procedural driving scenes and uncertainty-aware fallback. A richer UI/replay can help inspect failure cases after canonical trajectory logging exists. ROS, photorealistic video, multi-robot RL, LangGraph or large VLA/WAM integration should follow an explicit need and resource budget; they are not prerequisites for credible foundational research.

## 12.5 What the audit cannot establish

No historical training run was reproduced and no new model was trained. Saved metadata proves settings/runtime and a loadable artifact, not learning success or original command provenance. Six tests passed under the pinned base Python 3.10 stack; artifact inference ran under matching Python 3.13. A native HTTP TestClient check was blocked by missing `httpx`; direct Python handlers do not validate HTTP transport, concurrency or deployment. Streamlit's actual loop was instrumented headlessly, not visually operated in a browser. Optional LLM behavior was inspected but never called. No full automotive standard text, job advertisement or BMW internal design was inspected.

The read-only inference diagnostic uses one saved model and twenty scenes. Matching initial scenes improves control, but policy-dependent random events and lack of held-out guarantees remain. Passing BFS comparisons covers small static searches only. Reproduced POMDP counterexamples establish insufficiency, but do not measure how much each hidden variable caused training failure. No real-world robotics/driving, regulatory safety or broad generalization conclusion is supported.

## 12.6 Most valuable next development step

Create the scenario/task/observation/rollout contract and repair existing controller/reporting defects in one scoped approved change. Verify it with the concrete cases already failing in `reports/diagnostics/`. Freeze a reproducible classical baseline and label the old PPO as historical. Only then collect transition data and run the simplest meaningful predictive-model experiment. This sequence improves scientific interpretability before increasing algorithm or simulator complexity.
