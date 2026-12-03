import { defineConfig } from '@playwright/test'
import { join } from 'node:path'
const python = process.env.PYTHON || (process.platform === 'win32' ? join(process.env.LOCALAPPDATA || '', 'Programs/Python/Python310/python.exe') : 'python3')
export default defineConfig({
  testDir: './tests/browser', fullyParallel: false, workers: 1, retries: 0, timeout: 45000,
  outputDir: 'test-results', reporter: [['list'], ['json', { outputFile: '../runs/phase5/browser-results.json' }]],
  use: { baseURL: 'http://127.0.0.1:15173', channel: process.env.PLAYWRIGHT_CHANNEL || 'chrome', headless: true, trace: 'off', screenshot: 'off',
    launchOptions: { args: ['--enable-unsafe-swiftshader'] } },
  projects: [
    { name: 'desktop-1366', use: { viewport: { width: 1366, height: 768 } } },
    { name: 'desktop-1920', use: { viewport: { width: 1920, height: 1080 } } },
    { name: 'responsive-820', use: { viewport: { width: 820, height: 900 } } },
  ],
  webServer: [
    { command: `"${python}" -B -m src.api.launch --port 15173`, cwd: '..', url: 'http://127.0.0.1:15173/api/health', reuseExistingServer: false, timeout: 30000 },
  ],
})
