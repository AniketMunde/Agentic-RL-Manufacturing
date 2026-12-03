import { lazy, Suspense, useEffect, useState } from 'react'
import { NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { Activity, ChevronLeft, ChevronRight, Crosshair, Factory, LayoutDashboard, Play, SlidersHorizontal, BarChart3, RefreshCw } from 'lucide-react'
import { useQueryClient } from '@tanstack/react-query'
import { useHealth } from './queries'
import { useSession } from './session'
import { Button, ErrorBoundary, Notice, Status } from './ui'
import Overview from './Overview'
import MissionControl from './MissionControl'
import PredictivePlanning from './PredictivePlanning'
import Diagnostics from './Diagnostics'
const ModelEvaluation = lazy(() => import('./ModelEvaluation'))
const pages = [{ path: '/', name: 'Overview', subtitle: 'System capabilities and validated evidence', icon: LayoutDashboard }, { path: '/mission', name: 'Mission Control', subtitle: 'Canonical execution and recorded state playback', icon: Play }, { path: '/planning', name: 'Predictive Planning', subtitle: 'Public-state forecasts and actual planning proposals', icon: Crosshair }, { path: '/evaluation', name: 'Model Evaluation', subtitle: 'Compatible evidence, negative findings and scientific limits', icon: BarChart3 }, { path: '/diagnostics', name: 'Diagnostics', subtitle: 'Connection, controller provenance and execution events', icon: SlidersHorizontal }]
export default function App() {
  const location = useLocation();const health = useHealth();const client = useQueryClient();const { mission } = useSession();const [collapsed, setCollapsed] = useState(false)
  useEffect(() => { window.scrollTo(0, 0) }, [location.pathname])
  const page = pages.find(p => p.path === location.pathname) ?? pages[0]
  return <div className={`app-shell ${collapsed ? 'collapsed' : ''}`}>
    <a className="skip-link" href="#workspace">Skip to workspace</a>
    <aside className="sidebar"><div className="brand"><div className="brand-mark"><Factory size={21}/></div><div className="nav-label"><strong>MANUFACTURING</strong><span>Research operations</span></div></div><div className="nav-section nav-label">WORKSPACES</div><nav aria-label="Workspaces">{pages.map(p => <NavLink key={p.path} to={p.path} end aria-label={p.name} title={p.name}><p.icon size={18} strokeWidth={1.7}/><span className="nav-label">{p.name}</span></NavLink>)}</nav><div className="sidebar-bottom"><div className="environment"><span className="environment-dot"/><div className="nav-label"><strong>Local workspace</strong><span>Manufacturing simulation</span></div></div><Button className="collapse-control" onClick={() => setCollapsed(!collapsed)} aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}>{collapsed ? <ChevronRight size={17}/> : <><ChevronLeft size={17}/><span className="nav-label">Collapse navigation</span></>}</Button></div></aside>
    <div className="main-shell"><header className="topbar"><div className="breadcrumb"><Factory size={15}/><span>Operations</span><ChevronRight size={13}/><strong>{page.name}</strong></div><div className="topbar-right"><span className="local-label">LOCAL / RESEARCH</span><Status tone={health.isSuccess ? 'good' : health.isPending ? 'neutral' : 'bad'}>{health.isSuccess ? 'Backend connected' : health.isPending ? 'Connecting' : 'Backend disconnected'}</Status></div></header>
      <main id="workspace" tabIndex={-1}><div className="page-heading"><div><span className="eyebrow">WORKSPACE / {String(pages.indexOf(page) + 1).padStart(2, '0')}</span><h1>{page.name}</h1><p>{page.subtitle}</p></div><div className="context-action"><span><Activity size={14}/>{mission ? mission.episode_result.controller.effective_controller : 'No active mission'}</span><Button variant="quiet" aria-label="Refresh backend connection" onClick={() => void client.invalidateQueries()}><RefreshCw size={15}/></Button></div></div>
        {health.isError && <Notice error>Backend disconnected. Start the local Python API, then use Refresh backend connection. Existing session playback remains available.</Notice>}
        <ErrorBoundary><Suspense fallback={<div className="loading">Loading workspace…</div>}><Routes><Route path="/" element={<Overview/>}/><Route path="/mission" element={<MissionControl/>}/><Route path="/planning" element={<PredictivePlanning/>}/><Route path="/evaluation" element={<ModelEvaluation/>}/><Route path="/diagnostics" element={<Diagnostics/>}/><Route path="*" element={<Notice>Workspace not found. Use the navigation to select a workspace.</Notice>}/></Routes></Suspense></ErrorBoundary>
        <footer>Canonical manufacturing simulation <span>Frozen research evidence · no physical robot control</span></footer>
      </main>
    </div>
  </div>
}
