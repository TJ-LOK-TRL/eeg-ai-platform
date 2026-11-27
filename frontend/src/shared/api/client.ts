import axios, { type AxiosInstance } from 'axios';

// Every request goes to this same origin: in development Vite proxies /api
// (REST and WebSockets) to the backend (see vite.config.ts), in production a
// reverse proxy does. The session lives in an httpOnly cookie the browser
// attaches by itself - no code here ever sees or stores it.
export const apiClient: AxiosInstance = axios.create({
  withCredentials: true,
  // The backend rejects state-changing requests without it - its CSRF check
  // (see backend/core/csrf.py). A cross-site page can't add this header.
  headers: { 'X-Requested-With': 'XMLHttpRequest' },
});

// WebSocket URL for an /api path on this same origin.
export function wsUrl(path: string): string {
  const protocol: string = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${window.location.host}${path}`;
}

// Notified whenever the API answers 401 - the session expired or was signed
// out elsewhere. The auth context subscribes, to send the user back to the
// sign-in page instead of every screen failing on its own.
type UnauthorizedListener = () => void;
const unauthorizedListeners: Set<UnauthorizedListener> = new Set();

export function onUnauthorized(listener: UnauthorizedListener): () => void {
  unauthorizedListeners.add(listener);
  return () => {
    unauthorizedListeners.delete(listener);
  };
}

apiClient.interceptors.response.use(
  (response) => response,
  (error: unknown) => {
    if (axios.isAxiosError(error) && error.response?.status === 401) {
      unauthorizedListeners.forEach((listener) => listener());
    }
    return Promise.reject(error);
  },
);

// Distinguishes "the record was deleted elsewhere" from any other save
// failure (network down, validation error, ...) - only the former should
// ever prompt "close and lose it anyway?" instead of just refusing to close.
export function isNotFoundError(err: unknown): boolean {
  return axios.isAxiosError(err) && err.response?.status === 404;
}

// The backend's own explanation of a failed request (its `detail`), when it
// sent a readable one - otherwise `fallback`.
export function apiErrorMessage(err: unknown, fallback: string): string {
  if (axios.isAxiosError(err)) {
    const detail: unknown = err.response?.data?.detail;
    if (typeof detail === 'string') return detail;
    // Request validation errors: a list of {loc, msg}.
    if (Array.isArray(detail) && detail.length > 0 && typeof detail[0]?.msg === 'string') return detail[0].msg;
  }
  return err instanceof Error && err.message ? err.message : fallback;
}
