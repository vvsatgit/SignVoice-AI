import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const backend = 'http://127.0.0.1:8000';
const proxy = {
  '/api': { target: backend, changeOrigin: true },
  '/ws': { target: backend.replace('http', 'ws'), ws: true },
};

export default defineConfig({
  plugins: [react()],
  // MediaPipe ships a browser-ready ES module. Avoid stale optimized chunks
  // when the camera is opened long after the initial page load.
  optimizeDeps: { exclude: ['@mediapipe/tasks-vision'] },
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy,
  },
  preview: {
    host: '127.0.0.1',
    port: 4173,
    proxy,
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
    chunkSizeWarningLimit: 1800,
  },
});
