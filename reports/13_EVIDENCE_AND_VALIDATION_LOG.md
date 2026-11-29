# 13. Evidence and validation log

## 13.1 Audit identity and evidence hierarchy

Audit date: 29 November 2026, Europe/Berlin. Local HEAD `ab62bdaacfe5fe227d92769b406758b987884f82`; Git status was clean at the first inspection. Once the authorized report directory was created, `?? reports/` was expected. There are 61 tracked files, including bytecode, plus seven ignored model/result artifacts protected by hashes. All 22 Python source files (2,368 physical lines), configuration, requirements, ignore rules, three tests, two experiment wrappers, local artifacts and four available commits were inspected. IDE/cache files were inventoried; package implementations were inspected selectively for relevant SB3 defaults/API behavior.

Evidence precedence is unchanged source and executed diagnostics, then artifact contents/metadata, then public documentation, then explicit interpretation/proposal. All source line references point to the local unchanged snapshot. Online README contents were read separately because no README exists in the local tree. Remote sources were not fetched into Git and no assumptions of identical remote source were made.

## 13.2 Exact substantive commands and outputs

All commands were run from `C:\Users\admin\Desktop\agentic-rl-manufacturing` unless the script itself specifies otherwise. The following subprocess commands were logged by the diagnostic runner; output files are under `reports/evidence/`.

| Command | Exit | Captured output |
| --- | --- | --- |
| `git status --short` | 0 | `initial_git_status.txt` |
| `git log --all "--format=%H %aI %s" --stat` | 0 | `git_history.txt` |
| `git ls-files` | 0 | `tracked_inventory.txt` |
| `git check-ignore models/ppo_manufacturing.zip results/comparison.csv` | 0 | `ignored_artifacts.txt` |
| `C:\Users\admin\AppData\Local\Programs\Python\Python310\python.exe -B -m pytest src/tests -q -p no:cacheprovider --junitxml=reports/evidence/pytest.xml` | 0 | `pytest.txt` |

The parent PowerShell diagnostic invocations were:

```powershell
& 'C:\Users\admin\AppData\Local\Programs\Python\Python310\python.exe' -B reports/diagnostics/audit_repository.py 1> reports/diagnostic_stdout.txt 2> reports/diagnostic_stderr.txt
& 'C:\Users\admin\AppData\Local\Programs\Python\Python313\python.exe' -B reports/diagnostics/audit_repository.py --native 1> reports/diagnostic_native_stdout.txt 2> reports/diagnostic_native_stderr.txt
& 'C:\Users\admin\AppData\Local\Programs\Python\Python313\python.exe' -B reports/diagnostics/additional_checks.py 1> reports/additional_stdout.txt 2> reports/additional_stderr.txt
```

The first exited 1 at checkpoint deserialization after the successful tests and focused environment/controller probes. Its complete stdout/stderr is retained. The native run exited 0; it loaded the checkpoint, completed 20 paired-initial-state inference comparisons and caught/logged the unavailable HTTP TestClient. Two errors intentionally triggered by diagnostic probes are captured rather than treated as unexpected script crashes. The additional checks exited 0; they call API handlers directly, use a controller spy only for reporting assertions, compare A* with BFS and verify historical artifacts. They were repeated once after fixing diagnostic-only list aliasing/newline comparison; only the final structured follow-up output is authoritative. No second training/test campaign is implied.

Initial read-only discovery commands included `git status --short`, `git rev-parse HEAD`, `git remote -v`, `git ls-files`, `git log --all --date=iso --format='%h %ad %s' -25`, `git log --all --stat`, `git show ab62bda -- src/dashboard/dashboard.py`, `git ls-tree -r HEAD README.md` and `git log --all -- README.md`. The latter README queries returned no local file/history. `rg --files -g AGENTS.md -g '!node_modules' -g '!.git'` found no file (exit 1). `rg --files` with `.venv/.git/.idea/.pytest_cache/__pycache__` exclusions enumerated application files. `Get-Content` read every Python source/config/requirement file with one-based line numbers. Results CSVs and all report JSON evidence were read back. Model ZIP metadata was decoded and the native PPO was loaded without saving.

Python `-B -c` probes used `importlib.util.find_spec` and `importlib.metadata.version` for dependencies across the existing virtual environment and Python 3.10/3.12/3.13 installations. The venv was empty of application packages; Python 3.10 matched pinned core packages; Python 3.13 matched checkpoint packages; Python 3.12 supplied PDF generation/rendering. `where.exe python` and `where.exe pdftoppm` found none on PATH; `where.exe node` found Node; `where.exe dot` found no Graphviz. Listing the user home directory for ancestor instructions was access-denied; no application check depended on it and no permission escalation was needed. No dependency was installed.

The SB3 source inspection command was:

```powershell
& 'C:\Users\admin\AppData\Local\Programs\Python\Python310\python.exe' -B -c "import inspect;from stable_baselines3.common.buffers import RolloutBuffer;from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm; print(inspect.getsource(RolloutBuffer.compute_returns_and_advantage)); print(inspect.getsource(OnPolicyAlgorithm.collect_rollouts))" 1> reports/evidence/sb3_rollout_source.txt 2> reports/evidence/sb3_inspection_stderr.txt
```

It exited 0. Source confirms timeout terminal-observation bootstrapping and GAE. PNG result artifacts were visually inspected with the image viewer. PDFs use existing ReportLab and PDFium because Poppler is absent; PDF text/layout checks and rendered-page inspection are recorded by the quality-control script.

Document-generation iteration was confined to reports: the first math-rendering pass reported seven unsupported unbraced-expression errors (exit 0); explicit LaTeX braces resolved all eleven equations. The first PDF build then exited 1 because table-of-contents anchor IDs changed between layout passes. Resetting anchor IDs per pass resolved it. Subsequent builds succeeded. Page-flow/contents spacing was refined after visual inspection to remove unnecessarily sparse intermediate pages. These were document-generation defects, not changes to application behavior or test results.

Document-generation commands, all output confined to reports, are:

```powershell
& 'C:\Users\admin\AppData\Local\Programs\Python\Python310\python.exe' -B reports/diagnostics/render_math_assets.py
& 'C:\Users\admin\AppData\Local\Programs\Python\Python312\python.exe' -B reports/diagnostics/build_reports.py
& 'C:\Users\admin\AppData\Local\Programs\Python\Python312\python.exe' -B reports/diagnostics/quality_control.py
git status --short --untracked-files=all
```

## 13.3 Evidence file map

| Evidence | Supports |
| --- | --- |
| `repository_inventory.json`, `REPOSITORY_INVENTORY.md`, `tracked_inventory.txt` | Complete application/local-artifact inventory, imports, symbols and source spans |
| `git_history.txt`, `ignored_artifacts.txt` | Four local commits and exclusion of current artifacts |
| `runtime_versions.json`, `runtime_versions_native.json` | Separate test and artifact-native execution stacks |
| `pytest.txt`, `pytest.xml` | Six actual test outcomes and warning summary |
| `diagnostic_checks.json`, parent stdout/stderr | API/environment/controller checks and reproduced exceptions |
| `additional_checks.json` | Direct API/spy/timer/BFS/history verification |
| `checkpoint_archive.json`, `checkpoint_loaded.json` | Historical training stack, settings, network and optimizer |
| `existing_results_analysis.json` | Recomputed old metrics and NPY summaries |
| `seeded_checkpoint_diagnostic.json` | New inference-only diagnostic, all seeds/scenes/action counts |
| `sb3_rollout_source.txt` | Installed pinned SB3 GAE and rollout/timeout handling |
| `preservation_before.json`, `preservation_after.json`, `preservation_check.json` | All 68 original tracked/artifact hashes unchanged after diagnostics |
| `quality_control.json`, `generated_files.json`, `final_git_status.txt` | Final document checks, output inventory and reports-only Git changes |
| `pdf_qa/` | Rendered pages/contact sheets used for visual inspection |

## 13.4 Claim-to-evidence traceability

| Major claim | Direct support / epistemic status |
| --- | --- |
| Plans do not determine simulated tasks | Executor lines 105-136; environment reset lines 278-282; controlled invariance diagnostic. Verified |
| Observation aliases task/timer state | Environment observation lines 225-246; two explicit equal-observation probes. Verified |
| Carrying is partly observable | Active picked task adds dropoff channel, lines 238-242. Source-derived; not wholly absent |
| Dynamic probability is global per step | One random comparison at environment line 172; candidate generation lines 174-188. Source-derived |
| No learned world model | PPO-only training lines 85-99, actor/critic checkpoint, complete source inventory. Verified absence within inspected repository |
| Original PPO does not outperform A* | All three CSVs and recomputation. Descriptive result; not paired causal superiority proof |
| New PPO stalls/collides | Seeded diagnostic action counts and event metrics. Verified for one model, 20 scenes |
| Empty-path and zero-retry crashes | Tracebacks at rule_based line 79 and recovery line 69. Reproduced |
| Callback omits vector slots | Training lines 44-53 and synthetic four-slot input. Verified |
| Dashboard bypasses orchestrator | Imports/function body and headless loop instrumentation. Verified computation; browser UX untested |
| Recovery retries new scenes | Recovery lines 62-64 -> executor reset line 136. Source plus direct handler retry |
| Wrong API agent label | API restore line 234 before label line 236; direct spy with False override returns rl. Verified |
| Checkpoint stack mismatch | ZIP system_info versus requirements, pinned-load traceback and native successful load. Verified |
| Driving/world-model relevance is foundational | Comparison to absent state/dynamics/prediction/safety components and external literature. Explicit reasoned assessment |

## 13.5 External source verification

All cited paper metadata were checked on primary arXiv records; the report avoids unverified leaderboard figures. Report 06 provides exact titles/authors/years/links for eleven selected papers. Official SB3 2.3.2 documentation was checked separately from installed source and checkpoint SB3 2.8.0 evidence. Public ISO descriptions support only the conceptual standards discussion.

Simulator documentation and code-license pages were checked on official HighwayEnv, CommonRoad, SUMO, MetaDrive and CARLA sources, linked near claims in report 05. CommonRoad's JavaScript tool page and some older docs/GitLab URLs were inaccessible; official GitHub/getting-started sources supplied the narrower verified statements. A Windows guarantee for the entire CommonRoad ecosystem was not established. CARLA's legacy documentation redirected to the current UE5/1.0 guide; conflicting old requirements were not silently mixed. No simulator was locally installed or benchmarked.

The remote project README was assessed at its public main URL on the audit date, not treated as a local tracked file. No BMW internal system details, unpublished performance, exact job criteria or personal authorship claims were inferred from it. World Action Model terminology is explicitly nonuniform; the forward-model proposal is not presented as a completed joint WAM/VLA.

## 13.6 Quality-control gate and unresolved limits

The automated final gate validates all local source citations and line spans, required chapter names, 75 numbered questions, fenced blocks, chapter integration, PDF text/pages, mathematical-asset rendering and preservation hashes. Generated Mermaid is preserved in Markdown; the PDFs include compact vector summaries rather than screenshots of source code. Equations are rasterized at high resolution for reliable glyph rendering. A printed table of contents and PDF bookmarks support navigation.

Visual QA renders every PDF page, creates contact sheets, checks text/figure boundaries and inspects representative full pages for tables, equations, diagrams and Q&A. Machine checks cannot prove every research argument; claims were also reviewed against the unchanged source and actual logs. Final QC evidence states measured results, not a claim of universal correctness.

Remaining blockers/limits: native HTTP TestClient lacks httpx; no optional LLM invocation; no browser UI validation; no training reproduction; no driving-simulator installation or real hardware; no world-model implementation; no permission to fix source. These do not prevent completing this analysis/documentation task. Source defects remain deliberately unfixed and are prioritized for a separate approved development task.
