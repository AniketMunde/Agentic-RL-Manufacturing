# Manufacturing operations frontend

Dedicated local React interface for the validated Python manufacturing simulation.
Five workspaces: Overview, Mission Control, Predictive Planning, Model Evaluation,
and Diagnostics. The existing Streamlit application remains the legacy research UI.

## Launch

Requires Node.js22.12+ (tested24.19.0), npm, and the repository's existing Python
dependencies. From the repository root, start the API in a PowerShell terminal:

```powershell
$py310 = "$env:LOCALAPPDATA/Programs/Python/Python310/python.exe"
& $py310 -m uvicorn src.api.main:app --host 127.0.0.1 --port 8010
```

In a second terminal:

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

Open http://127.0.0.1:5173. npm.cmd avoids Windows PowerShell script-policy conflicts.
The local Vite proxy forwards /api to127.0.0.1:8010. Override `API_TARGET` before
launching Vite to use a different local API. Ports are strict; existing servers are
never stopped automatically. Bindings are loopback only; no production hosting or
security claim is made. For a built preview: `npm.cmd run build`, then
`npm.cmd run preview` (same proxy; keep the API running).

## Validation

```powershell
npm.cmd run validate
npm.cmd run test:browser
```

Playwright uses installed Chrome by default. It owns one isolated built-application test server on
port15173 and tests1366x768,1920x1080 and820x900. `PYTHON` can override the
Python executable. If using a separately installed Playwright Chromium, set
`PLAYWRIGHT_CHANNEL=chromium`; no browser download runs automatically.
Tests capture at most five workspace screenshots under reports/phase5/screenshots.
Python regression, from repository root: `python -m pytest -q`.

## Contracts and limits

Mission execution uses /planning/run, /run_episode and /curriculum/run. Read-only
/product/evidence and /product/catalog provide bounded existing results and
sanitized accepted profiles. No JavaScript simulator or neural training exists.
Mission execution finishes before playback. One canonical frame drives both
renderers; 3D only interpolates its visual robot pose. WebGL absence falls back to2D.
3D and analytics load on demand; procedural geometry, bounded pixel ratio and
demand rendering limit idle work. Recent missions/errors are tab-local and bounded.
Accepted PPO requires the preserved local checkpoint and its compatible curriculum.
Missing checkpoints fail explicitly. A* remains the operational default; Stage3
neural policies/world models and probabilistic MPC remain unaccepted experiments.
This is manufacturing simulation, with no autonomous-driving or physical-robot claim.

The final release can serve both the built frontend and API with the repository-root start-local.ps1 launcher (or python -m src.api.launch), on loopback8010. See the root README for setup and final results. The16x16 demonstration loads one saved canonical A* record; no new mission is executed when loading it.
