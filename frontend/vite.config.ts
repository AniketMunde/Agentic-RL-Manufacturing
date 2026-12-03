import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwind from '@tailwindcss/vite'

const proxy = { '/api': { target: process.env.API_TARGET || 'http://127.0.0.1:8010', rewrite: (p: string) => p.replace(/^\/api/, '') } }
export default defineConfig({
  plugins: [react(), tailwind()],
  server: { host: '127.0.0.1', port: 5173, strictPort: true, proxy },
  preview: { host: '127.0.0.1', port: 5173, strictPort: true, proxy },
  build: { chunkSizeWarningLimit: 700 },
})
