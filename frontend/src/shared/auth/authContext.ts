import { createContext, useContext } from 'react';

import type { User } from '../api/auth';

export type AuthState =
  | { status: 'loading' } // checking for an existing session on startup
  | { status: 'signedOut' }
  | { status: 'signedIn'; user: User };

export interface AuthContextValue {
  state: AuthState;
  login: (username: string, password: string) => Promise<void>;
  register: (username: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
}

export const AuthContext = createContext<AuthContextValue | null>(null);

export function useAuth(): AuthContextValue {
  const value: AuthContextValue | null = useContext(AuthContext);
  if (value === null) throw new Error('useAuth must be used inside <AuthProvider>');
  return value;
}

// The signed-in user - for components that only render behind
// <RequireAuth>, where there always is one.
export function useCurrentUser(): User {
  const { state } = useAuth();
  if (state.status !== 'signedIn') throw new Error('useCurrentUser used outside a signed-in area');
  return state.user;
}
