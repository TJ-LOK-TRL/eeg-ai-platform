import type { ReactNode } from 'react';
import { Navigate, useLocation } from 'react-router-dom';

import { useAuth } from './authContext';

// Everything inside requires a signed-in user; anyone else is sent to the
// sign-in page, which brings them back here afterwards.
export function RequireAuth({ children }: { children: ReactNode }): JSX.Element {
  const { state } = useAuth();
  const location = useLocation();

  if (state.status === 'loading') {
    return <div className="auth-splash">Loading...</div>;
  }
  if (state.status === 'signedOut') {
    return <Navigate to="/login" replace state={{ from: `${location.pathname}${location.search}` }} />;
  }
  return <>{children}</>;
}
