import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

// The dev server proxies every /api request (REST and WebSockets) to the
// backend, so the browser only ever talks to this one origin: the session
// cookie is first-party, no CORS is involved, and only this port needs to
// be reachable (or forwarded). In production the same split is a reverse
// proxy's job.
export default defineConfig(({ mode }) => {
  // An empty prefix loads every variable - .env files and the process
  // environment (docker-compose sets VITE_API_PROXY_TARGET there).
  const env: Record<string, string> = loadEnv(mode, '.', '');
  const apiTarget: string = env.VITE_API_PROXY_TARGET || 'http://localhost:8001';
  return {
    plugins: [react()],
    server: {
      proxy: {
        '/api': { target: apiTarget, ws: true },
      },
    },
  };
});
