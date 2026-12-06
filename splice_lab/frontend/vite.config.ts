/// <reference types="vitest" />
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Playground: /api is proxied (streaming included) to the FastAPI backend (splice_lab/backend/server.py) on 127.0.0.1:8000.
// fs.allow: the recorded fallback (../data/generation_recordings.json) lives next to the frontend folder.
export default defineConfig({
  plugins: [react()],
  publicDir: false,
  server: { host: '127.0.0.1', port: 5173, strictPort: true, proxy: { '/api': 'http://127.0.0.1:8000' }, fs: { allow: ['..'] } },
  preview: { host: '127.0.0.1', port: 5173, strictPort: true, proxy: { '/api': 'http://127.0.0.1:8000' } },
  test: { environment: 'jsdom', globals: true, setupFiles: './src/test/setup.ts' },
});
