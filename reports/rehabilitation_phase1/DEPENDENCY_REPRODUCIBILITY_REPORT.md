# Dependency and runtime reproducibility

## Selected runtime and evidence

Supported development target: Windows x64, **CPython 3.10.11**. This existing runtime
matches the repository's original core pins and now passes domain/environment,
SB3 forward-only, real HTTP and headless Streamlit integration checks. Choosing it
avoids unnecessary upgrades or installing Torch again. The original `.venv` lacks
application dependencies; this work uses the existing base installation explicitly.
No package was installed or upgraded.

| Package | Selected version | Validation scope |
| --- | --- | --- |
| NumPy | 1.26.4 | Spaces, observations, RNG, callback arrays |
| Gymnasium | 0.29.1 | Raw reset/step, env checker and Monitor/VecEnv |
| Stable-Baselines3 | 2.3.2 | MultiInputPolicy construction/forward; callback integration |
| PyTorch | 2.3.1 | CPU policy initialization/forward only; no learn |
| FastAPI | 0.111.0 | Request/response validation and isolated API execution |
| Pydantic | 2.8.2 | Strict request and typed response schemas |
| Streamlit | 1.36.0 | AppTest headless real script/widget execution |
| httpx | 0.28.1 | Already installed; HTTP TestClient transport |
| pytest | 8.2.2 | Behavioral regression suite |
| PyYAML | 6.0.1 | External location/environment configuration |

Pandas 2.2.2, matplotlib 3.8.4 and Pillow 10.4.0 are retained. Unused direct pins for
torchvision, networkx, LangChain/OpenAI frameworks and requests were removed from
the application requirements; existing installed distributions were not uninstalled.
The deterministic planner does not call an LLM. This is a dependency specification
change, not a claim of a recreated clean environment.

## Reproducible specifications

`requirements.txt` lists direct runtime/test dependencies, including httpx because
real HTTP tests require it. `requirements.lock.txt` contains the **87-package** active
Windows/Python-3.10 closure of those roots, using existing installed distribution
versions. Requirement markers/extras were evaluated for this platform with no extra
features. `dependency_closure.json` records roots, versions and an empty unsatisfied-
requirement list. `python -m pip check` reported **No broken requirements found**.

The lock is platform/interpreter-specific, not a universal Linux/Python-3.13 lock or
a binary-wheel hash lock. It does not claim bitwise reproducible numeric execution
on every machine. A clean install was **not performed**: that would download large
packages unnecessarily. Use the README setup instructions on the supported runtime
and validate with pip check and the same test command. Dependency closure validation
plus actual integration testing establishes compatibility of this existing runtime;
fresh-machine installation remains a documented limitation.

## Historical checkpoint runtime stays separate

Historical ZIP metadata identifies Python 3.13.13, NumPy 2.4.4, SB3 2.8.0, Torch
2.12.0+cpu, Gymnasium 1.2.3 and Cloudpickle 3.1.2. A pinned-stack load was reproduced
with `ModuleNotFoundError: numpy._core.numeric`. That is a real artifact mismatch,
not repaired by monkeypatching NumPy names or retraining weights. Observation v2
also differs architecturally, so the historical checkpoint is rejected before
deserialization and cannot accidentally control the new benchmark.

The historical audit used an already matching Python 3.13 runtime to inspect that
artifact. Phase 1 does not require installing or mixing that stack into development.
`artifacts/historical_v1/HISTORICAL_RUNTIME.md` and the baseline manifest preserve it.

## Diagnostics and warnings

The suite reports existing matplotlib/pyparsing and multipart deprecations. SB3's
generic checker warns about float, small, multidimensional grid/task/schedule arrays.
The actual MultiInputPolicy treats these non-uint8 inputs with flatten extractors,
and its forward contract is tested. These warnings are retained rather than hidden;
they do not assert suitability of SB3's default image CNN for an 8-channel 3x3 grid.

No training campaign, GPU requirement, cloud service or physical robot was added.
One untrained policy is constructed in tests and remains at zero training timesteps.
The training entry point explicitly raises before any learning or weight save.
