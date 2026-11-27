import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react';

import * as authApi from '../api/auth';
import { onUnauthorized } from '../api/client';
import { AuthContext, type AuthContextValue, type AuthState } from './authContext';

// Owns "who is signed in" for the whole app. The session itself is an
// httpOnly cookie the browser manages - this only mirrors whether there is
// a valid one, and who it belongs to.
export function AuthProvider({ children }: { children: ReactNode }): JSX.Element {
  const [state, setState] = useState<AuthState>({ status: 'loading' });

  useEffect(() => {
    let cancelled = false;
    authApi
      .getCurrentUser()
      .then((user) => {
        if (!cancelled) setState({ status: 'signedIn', user });
      })
      .catch(() => {
        if (!cancelled) setState({ status: 'signedOut' });
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Any 401 from anywhere in the app means the session is gone (expired,
  // signed out in another tab) - back to sign-in rather than every screen
  // failing on its own.
  useEffect(() => onUnauthorized(() => setState({ status: 'signedOut' })), []);

  const login = useCallback(async (username: string, password: string): Promise<void> => {
    setState({ status: 'signedIn', user: await authApi.login(username, password) });
  }, []);

  const register = useCallback(async (username: string, password: string): Promise<void> => {
    setState({ status: 'signedIn', user: await authApi.register(username, password) });
  }, []);

  const logout = useCallback(async (): Promise<void> => {
    try {
      await authApi.logout();
    } finally {
      setState({ status: 'signedOut' });
    }
  }, []);

  const value: AuthContextValue = useMemo(() => ({ state, login, register, logout }), [state, login, register, logout]);
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
