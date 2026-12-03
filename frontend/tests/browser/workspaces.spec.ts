import { test, expect, type Page } from '@playwright/test'
import { mkdir, writeFile } from 'node:fs/promises'
import type { Mission } from '../../src/types'
async function editSetup(page: Page) { const button = page.getByRole('button', { name: 'Edit next configuration' });if (await button.isVisible()) await button.click() }
const names = ['Overview', 'Mission Control', 'Predictive Planning', 'Model Evaluation', 'Diagnostics']
async function navigate(page: Page, name: string) { await page.getByRole('navigation', { name: 'Workspaces' }).getByRole('link', { name, exact: true }).click();await expect(page.getByRole('heading', { name, exact: true, level: 1 })).toBeVisible() }
async function noOverflow(page: Page) { expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBe(true) }
async function setRange(page: Page, label: string, value: number) { const range = page.getByRole('slider', { name: label });await range.fill(String(value));await range.dispatchEvent('input') }

test('five workspaces, real canonical missions, replay, forecasts and analytics', async ({ page }, info) => {
  const errors: string[] = [];page.on('pageerror', e => errors.push(e.message));page.on('console', m => { if (m.type() === 'error') errors.push(m.text()) })
  const started = Date.now();await page.goto('/');await expect(page.getByText('Backend connected', { exact: true })).toBeVisible()
  await expect(page.getByText('Latest validated planning benchmark', { exact: true })).toBeVisible()
  const startup = Date.now() - started
  const screenshot = async (name: string) => { if (!process.env.NO_SCREENSHOTS && info.project.name === 'desktop-1366' && ['predictive-planning', 'model-evaluation', 'diagnostics'].includes(name)) { await page.evaluate(() => { window.scrollTo(0, 0);(document.activeElement as HTMLElement)?.blur() });await page.evaluate(() => new Promise(requestAnimationFrame));await mkdir('../reports/phase5/screenshots', { recursive: true });await page.screenshot({ path: `../reports/phase5/screenshots/${name}.png`, fullPage: true }) } }
  await expect(page.getByText(/compatible local profiles available/)).toBeVisible()
  await noOverflow(page);await screenshot('overview')
  await page.getByRole('button', { name: 'Collapse sidebar' }).click();await noOverflow(page);await page.getByRole('button', { name: 'Expand sidebar' }).click()
  await navigate(page, 'Mission Control')
  const responsePromise = page.waitForResponse(r => r.url().endsWith('/api/planning/run') && r.request().method() === 'POST')
  await page.getByRole('button', { name: 'Start mission', exact: true }).click()
  const response = await responsePromise;expect(response.status()).toBe(200);const payload = await response.json() as Mission
  const episode = payload.episode_result;expect(episode.controller.effective_controller).toBe('astar');expect(episode.controller.fallback_occurred).toBe(false)
  await expect(page.getByTestId('canonical-view')).toHaveAttribute('data-state-step', '0')
  await page.getByRole('button', { name: 'Single step', exact: true }).click()
  await expect(page.getByTestId('canonical-view')).toHaveAttribute('data-robot', episode.trajectory[0].state_after.robot_pos.join(','))
  await page.getByRole('button', { name: 'Resume playback' }).click();await expect(page.getByTestId('canonical-view')).not.toHaveAttribute('data-state-step', '1');await page.getByRole('button', { name: 'Pause playback' }).click()
  await setRange(page, 'Mission timeline', 3);await expect(page.getByTestId('canonical-view')).toHaveAttribute('data-robot', episode.trajectory[2].state_after.robot_pos.join(','))
  await page.getByRole('combobox', { name: 'Playback speed' }).selectOption('4')
  await page.getByRole('button', { name: 'Zoom in' }).click();await page.getByRole('button', { name: 'Reset camera' }).click()
  await page.getByRole('img', { name: /^Canonical manufacturing occupancy grid/ }).press('ArrowRight');await page.getByRole('button', { name: 'Reset camera' }).click()
  await page.getByRole('button', { name: /^Cell 0,0:/ }).press('Enter');await expect(page.getByText(/Cell \[0, 0\]/)).toBeVisible()
  await page.getByRole('button', { name: '3D', exact: true }).click()
  await expect(page.getByTestId('scene-3d')).toBeVisible();await expect(page.getByTestId('scene-3d')).toHaveAttribute('data-position', episode.trajectory[2].state_after.robot_pos.join(','))
  await page.getByRole('button', { name: 'Single step', exact: true }).click();await expect(page.getByTestId('scene-3d')).toHaveAttribute('data-step', '4')
  const expectedCell = episode.trajectory[3].state_after.robot_pos.map(v => v.toFixed(3)).join(',')
  await expect(page.getByTestId('scene-3d')).toHaveAttribute('data-rendered-cell', expectedCell)
  const box = await page.locator('[data-testid="scene-3d"] canvas').boundingBox();expect(box).not.toBeNull()
  if (box) { await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);await page.mouse.down();await page.mouse.move(box.x + box.width / 2 + 35, box.y + box.height / 2 + 15, { steps: 4 });await page.mouse.up() }
  await page.getByRole('button', { name: 'Zoom 3D in' }).click();await page.getByRole('button', { name: 'Reset 3D camera' }).click()
  await setRange(page, 'Mission timeline', 6);await expect(page.getByTestId('scene-3d')).toHaveAttribute('data-carrying', 'true')
  await expect(page.getByTestId('scene-3d')).toHaveAttribute('data-rendered-cell', episode.trajectory[5].state_after.robot_pos.map(v => v.toFixed(3)).join(','))
  await screenshot('mission-3d')
  const threeCanvas = await page.locator('[data-testid="scene-3d"] canvas').count();expect(threeCanvas).toBe(1)
  await page.getByRole('button', { name: '2D', exact: true }).click();await expect(page.getByTestId('robot-2d')).toHaveAttribute('data-position', episode.trajectory[5].state_after.robot_pos.join(','));await expect(page.getByTestId('payload-2d')).toBeVisible();await screenshot('mission-2d')
  await page.getByRole('button', { name: 'Reset playback' }).click();await expect(page.getByTestId('frame-label')).toHaveText('0')
  await setRange(page, 'Mission timeline', episode.steps);await expect(page.getByTestId('canonical-view')).toHaveAttribute('data-robot', episode.final_state.robot_pos.join(','))
  await noOverflow(page)
  // Repeat actual mission and verify state resets instead of appending trajectories.
  await editSetup(page)
  const repeatPromise = page.waitForResponse(r => r.url().endsWith('/api/planning/run'));await page.getByRole('button', { name: 'Start mission', exact: true }).click();await repeatPromise;await expect(page.getByTestId('frame-label')).toHaveText('0')
  await editSetup(page)
  await page.getByRole('combobox', { name: 'Mission source' }).selectOption('command')
  await page.getByRole('spinbutton', { name: 'Scenario seed' }).fill('3');await page.getByRole('spinbutton', { name: 'Step budget' }).fill('100')
  const commandPromise = page.waitForResponse(r => r.url().endsWith('/api/run_episode'));await page.getByRole('button', { name: 'Start mission', exact: true }).click();const commandResult = await (await commandPromise).json() as Mission
  expect(commandResult.episode_result.controller.effective_controller).toBe('astar');expect(commandResult.episode_result.seed).toBe(3)
  await editSetup(page)
  await page.getByRole('combobox', { name: 'Mission source' }).selectOption('accepted');await expect(page.getByRole('combobox', { name: 'Accepted profile' })).toBeVisible()
  let acceptedSteps: number | null = null
  const acceptedCatalog = await (await page.request.get('/api/product/catalog')).json() as { profiles: { available: boolean }[] }
  if (acceptedCatalog.profiles.some(p => p.available)) {
    const acceptedPromise = page.waitForResponse(r => r.url().endsWith('/api/curriculum/run'));await page.getByRole('button', { name: 'Start mission', exact: true }).click();const acceptedResponse = await acceptedPromise;expect(acceptedResponse.status()).toBe(200);const acceptedResult = await acceptedResponse.json() as Mission
    expect(acceptedResult.episode_result.controller.effective_controller).toBe('ppo');expect(acceptedResult.episode_result.controller.fallback_occurred).toBe(false);acceptedSteps = acceptedResult.episode_result.steps
  } else {
    await expect(page.getByRole('button', { name: 'Start mission', exact: true })).toBeDisabled()
    await expect(page.getByRole('combobox', { name: 'Accepted profile' })).toContainText('unavailable')
  }
  await navigate(page, 'Predictive Planning');const planningPromise = page.waitForResponse(r => r.url().endsWith('/api/planning/run'));await page.getByRole('button', { name: 'Execute planning mission' }).click();const planned = await (await planningPromise).json() as Mission
  expect(planned.planning?.decisions[0].selected_action).toBe(planned.episode_result.trajectory[0].action)
  await expect(page.getByText('Candidate alternatives', { exact: true })).toBeVisible();await page.getByRole('combobox', { name: 'Occupancy horizon' }).selectOption('3')
  await page.getByRole('radio', { name: 'Inspect candidate 2' }).check();await setRange(page, 'Decision index', 1)
  await page.getByText('Predictor identifier', { exact: true }).click()
  await expect(page.getByText('phase3b_empirical_age_hazard', { exact: true })).toBeVisible();await noOverflow(page);await screenshot('predictive-planning')
  await navigate(page, 'Model Evaluation');await expect(page.getByRole('heading', { name: 'Measured results' })).toBeVisible()
  await page.getByRole('combobox', { name: 'Compatible experiment group' }).selectOption('navigation_cross');await expect(page.getByTestId('evidence-scope')).toContainText('Stage3')
  await page.getByRole('combobox', { name: 'Compatible experiment group' }).selectOption('temporal');await expect(page.getByRole('combobox', { name: 'Metric' })).toHaveValue('brier')
  await page.getByRole('combobox', { name: 'Compatible experiment group' }).selectOption('final_primary');await page.getByRole('combobox', { name: 'Metric', exact: true }).selectOption('latency');await page.getByRole('combobox', { name: 'Latency scale' }).selectOption('log')
  await expect(page.getByText('Logarithmic latency axis (ms)', { exact: false })).toBeVisible();await noOverflow(page);await screenshot('model-evaluation')
  await navigate(page, 'Diagnostics');await page.getByRole('combobox', { name: 'Event type' }).selectOption('collisions');await page.getByRole('combobox', { name: 'Event type' }).selectOption('all')
  await page.getByRole('searchbox', { name: 'Find event' }).fill('UP');await page.getByRole('searchbox', { name: 'Find event' }).fill('')
  await page.getByRole('button', { name: 'Operating boundaries' }).click();await expect(page.getByRole('dialog')).toBeVisible();await page.keyboard.press('Escape');await expect(page.getByRole('dialog')).not.toBeVisible()
  await noOverflow(page);await screenshot('diagnostics');expect(errors).toEqual([])
  const performance = await page.evaluate(() => {
    const nav = window.performance.getEntriesByType('navigation')[0] as PerformanceNavigationTiming
    const memory = (window.performance as Performance & { memory?: { usedJSHeapSize: number } }).memory
    return { domContentLoadedMs: nav.domContentLoadedEventEnd, loadEventMs: nav.loadEventEnd, usedJSHeapBytes: memory?.usedJSHeapSize ?? null }
  })
  await mkdir('../runs/phase5', { recursive: true });await writeFile(`../runs/phase5/performance-${info.project.name}.json`, JSON.stringify({ startupToConnectedMs: startup, ...performance, browser: page.context().browser()?.version(), missionSteps: episode.steps, planningSteps: planned.episode_result.steps, instructionSteps: commandResult.episode_result.steps, acceptedPpoSteps: acceptedSteps, scope: 'One local automated browser session; not an FPS, stable memory or production claim', workspaces: names, consoleErrors: errors }, null, 2))
})

test('disconnection, request failure, recovery and browser-session isolation', async ({ page, context }) => {
  await page.goto('/mission');await expect(page.getByText('Backend connected', { exact: true })).toBeVisible()
  await page.route('**/api/planning/run', route => route.fulfill({ status: 409, contentType: 'application/json', body: JSON.stringify({ detail: 'Selected controller unavailable; no fallback.' }) }))
  await page.getByRole('button', { name: 'Start mission', exact: true }).click();await expect(page.getByRole('alert')).toContainText('Selected controller unavailable')
  await page.unroute('**/api/planning/run');await page.getByRole('button', { name: 'Start mission', exact: true }).click();await expect(page.getByTestId('canonical-view')).toBeVisible()
  const isolated = await context.browser()!.newContext();const other = await isolated.newPage();await other.goto(new URL('/mission', page.url()).href);await expect(other.getByText('Ready for a canonical mission')).toBeVisible();await isolated.close()
  await editSetup(page)
  await page.route('**/api/health', route => route.fulfill({ status: 503, contentType: 'application/json', body: '{}' }));await page.getByRole('button', { name: 'Refresh backend connection' }).click();await expect(page.getByText('Backend disconnected', { exact: true })).toBeVisible();await expect(page.getByRole('button', { name: 'Start mission', exact: true })).toBeDisabled()
  await page.getByRole('button', { name: 'Single step', exact: true }).click();await expect(page.getByTestId('frame-label')).toHaveText('1')
  await page.unroute('**/api/health');await page.getByRole('button', { name: 'Refresh backend connection' }).click();await expect(page.getByText('Backend connected', { exact: true })).toBeVisible()
})

test('WebGL absence keeps synchronized 2D fallback usable', async ({ page }) => {
  await page.addInitScript(() => { const original = HTMLCanvasElement.prototype.getContext;HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, ...args: Parameters<typeof original>) { return String(args[0]).startsWith('webgl') ? null : original.apply(this, args) } as typeof original })
  await page.goto('/mission');await expect(page.getByText('Backend connected', { exact: true })).toBeVisible();await page.getByRole('button', { name: 'Start mission', exact: true }).click();await expect(page.getByTestId('canonical-view')).toBeVisible()
  await page.getByRole('button', { name: '3D', exact: true }).click();await expect(page.getByText('WebGL unavailable. Showing the synchronized 2D view.')).toBeVisible()
  await page.getByRole('button', { name: 'Single step', exact: true }).click();await expect(page.getByTestId('robot-2d')).toHaveAttribute('data-position', await page.getByTestId('canonical-view').getAttribute('data-robot') ?? '')
})

test('fitted floor, visible playback, recorded identity and 125 percent layout emulation', async ({ browser }, info) => {
  const original = info.project.use.viewport!;const context = await browser.newContext({ viewport: { width: Math.floor(original.width / 1.25), height: Math.floor(original.height / 1.25) }, deviceScaleFactor: 1.25, reducedMotion: 'reduce' })
  const page = await context.newPage();const errors: string[] = [];page.on('pageerror', e => errors.push(e.message))
  try {
    await page.goto('http://127.0.0.1:15173/mission');await expect(page.getByText('Backend connected', { exact: true })).toBeVisible()
    const result = page.waitForResponse(r => r.url().endsWith('/api/planning/run'));await page.getByRole('button', { name: 'Start mission', exact: true }).click();const payload = await (await result).json() as Mission
    await expect(page.getByText('Initial frame', { exact: true })).toBeVisible();await expect(page.getByText('Final outcome: success', { exact: true })).toBeVisible()
    await expect(page.getByTestId('frame-label')).toHaveText('0');await noOverflow(page)
    const timeline = await page.getByRole('slider', { name: 'Mission timeline' }).boundingBox();expect(timeline).not.toBeNull();expect(timeline!.y + timeline!.height).toBeLessThanOrEqual(Math.floor(original.height / 1.25))
    const gridBefore = await page.getByTestId('fitted-grid').boundingBox();const svgBox = await page.getByRole('img', { name: /^Canonical manufacturing occupancy grid/ }).boundingBox()
    expect(gridBefore).not.toBeNull();expect(svgBox).not.toBeNull()
    await page.mouse.move(svgBox!.x + 40, svgBox!.y + 90);await page.mouse.down();await page.mouse.move(svgBox!.x + 70, svgBox!.y + 90, { steps: 4 });await page.mouse.up()
    const gridAfter = await page.getByTestId('fitted-grid').boundingBox();expect(gridAfter!.x - gridBefore!.x).toBeGreaterThan(28);expect(gridAfter!.x - gridBefore!.x).toBeLessThan(32)
    await page.getByRole('button', { name: 'Reset camera' }).click()
    const sizes = await page.getByTestId('fitted-grid').evaluate(el => { const bounds = el.getBoundingClientRect();const frame = el.closest('[data-testid="grid-view"]')!.getBoundingClientRect();return { grid: bounds.height, frame: frame.height } })
    expect(sizes.grid / sizes.frame).toBeGreaterThan(.8);expect(sizes.grid / sizes.frame).toBeLessThanOrEqual(1.05)
    await page.getByRole('button', { name: '3D', exact: true }).click();await expect(page.getByTestId('scene-3d')).toBeVisible()
    await expect.poll(async () => Number(await page.getByTestId('scene-3d').getAttribute('data-floor-height'))).toBeGreaterThan(.65)
    expect(Number(await page.getByTestId('scene-3d').getAttribute('data-floor-width'))).toBeLessThanOrEqual(1)
    await page.getByRole('button', { name: 'Reset 3D camera' }).click();await setRange(page, 'Mission timeline', 6)
    await expect(page.getByTestId('scene-3d')).toHaveAttribute('data-carrying', 'true');await expect(page.getByTestId('scene-3d')).toHaveAttribute('data-rendered-cell', payload.episode_result.trajectory[5].state_after.robot_pos.map(v => v.toFixed(3)).join(','))
    await editSetup(page);await page.getByRole('combobox', { name: 'Controller', exact: true }).selectOption('risk_aware_mpc')
    await expect(page.locator('.recorded-controller > strong')).toHaveText('Classical A*');await expect(page.getByText(/Selected: Risk-aware MPC/)).toBeVisible()
    await page.getByRole('button', { name: 'Collapse setup' }).click();await noOverflow(page)
    expect(errors).toEqual([])
  } finally { await context.close() }
})

test('industrial recording uses canonical16x16 states and only A* without new execution', async ({ page }, info) => {
  const errors: string[] = [];page.on('pageerror', e => errors.push(e.message))
  await page.goto('/mission');await expect(page.getByText('Backend connected', { exact: true })).toBeVisible()
  await page.getByRole('combobox', { name: 'Mission source' }).selectOption('industrial')
  await expect(page.getByRole('combobox', { name: 'Demonstration controller' })).toBeDisabled()
  const response = page.waitForResponse(r => r.url().endsWith('/api/product/demo'))
  await page.getByRole('button', { name: 'Load demonstration' }).click();const payload = await (await response).json() as Mission
  expect(payload.episode_result.final_state.grid_shape).toEqual([16,16]);expect(payload.episode_result.tasks_completed).toBe(4)
  await setRange(page,'Mission timeline',50);await expect(page.getByTestId('robot-2d')).toHaveAttribute('data-position',payload.episode_result.trajectory[49].state_after.robot_pos.join(','))
  await noOverflow(page)
  if(!process.env.NO_SCREENSHOTS && info.project.name==='desktop-1920') { await page.evaluate(()=>window.scrollTo(0,0));await mkdir('../reports/phase5/screenshots',{recursive:true});await page.screenshot({path:'../reports/phase5/screenshots/industrial-2d.png',fullPage:true}) }
  await page.getByRole('button',{name:'3D',exact:true}).click();await expect(page.getByTestId('scene-3d')).toHaveAttribute('data-rendered-cell',payload.episode_result.trajectory[49].state_after.robot_pos.map(v=>v.toFixed(3)).join(','))
  await noOverflow(page)
  if(!process.env.NO_SCREENSHOTS && info.project.name==='desktop-1920') await page.screenshot({path:'../reports/phase5/screenshots/industrial-3d.png',fullPage:true})
  expect(errors).toEqual([])
})
