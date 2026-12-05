/// <reference types="vitest" />
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// One port for the laptop: Vite serves the site and proxies /v1 to the FastAPI backend (127.0.0.1:8000).
// Static verified data (research.json, catalog.json, verification_report.json, fallback/) is served from ../data.
const backend = process.env.SPLICE_LAB_BACKEND ?? 'http://127.0.0.1:8000';

export default defineConfig({
  plugins: [react()],
  publicDir: '../data',
  server: { host: '127.0.0.1', port: 5173, strictPort: true, proxy: { '/v1': { target: backend, changeOrigin: false } } },
  preview: { host: '127.0.0.1', port: 5173, strictPort: true, proxy: { '/v1': { target: backend } } },
  test: { environment: 'jsdom', globals: true, setupFiles: './src/test/setup.ts' },
});
