import { useEffect, useState, type FormEvent } from 'react';
import { Navigate, useLocation } from 'react-router-dom';

import { getAuthOptions } from '../shared/api/auth';
import { apiErrorMessage } from '../shared/api/client';
import { useAuth } from '../shared/auth/authContext';

type Mode = 'login' | 'register';

// Same rules the backend enforces (backend/modules/auth/schemas.py) - checked
// here too only so a typo is caught before a round trip.
const USERNAME_PATTERN = /^[A-Za-z0-9_.-]{3,64}$/;
const MIN_PASSWORD_LENGTH = 8;

function registrationProblem(username: string, password: string, confirmPassword: string): string | null {
  if (!USERNAME_PATTERN.test(username)) return 'Username: 3-64 characters - letters, digits, dot, dash or underscore.';
  if (password.length < MIN_PASSWORD_LENGTH) return `Password: at least ${MIN_PASSWORD_LENGTH} characters.`;
  if (password !== confirmPassword) return 'The passwords do not match.';
  return null;
}

export function LoginPage(): JSX.Element {
  const { state, login, register } = useAuth();
  const location = useLocation();
  const [mode, setMode] = useState<Mode>('login');
  const [allowRegistration, setAllowRegistration] = useState<boolean>(false);
  const [username, setUsername] = useState<string>('');
  const [password, setPassword] = useState<string>('');
  const [confirmPassword, setConfirmPassword] = useState<string>('');
  const [error, setError] = useState<string>('');
  const [submitting, setSubmitting] = useState<boolean>(false);

  useEffect(() => {
    getAuthOptions()
      .then((options) => setAllowRegistration(options.allow_registration))
      .catch(() => setAllowRegistration(false));
  }, []);

  if (state.status === 'signedIn') {
    const from: string = (location.state as { from?: string } | null)?.from ?? '/';
    return <Navigate to={from} replace />;
  }

  function switchMode(next: Mode): void {
    setMode(next);
    setError('');
    setPassword('');
    setConfirmPassword('');
  }

  async function handleSubmit(event: FormEvent): Promise<void> {
    event.preventDefault();
    if (mode === 'register') {
      const problem: string | null = registrationProblem(username, password, confirmPassword);
      if (problem) {
        setError(problem);
        return;
      }
    }
    setSubmitting(true);
    setError('');
    try {
      if (mode === 'login') await login(username, password);
      else await register(username, password);
    } catch (err) {
      setError(apiErrorMessage(err, mode === 'login' ? 'Sign-in failed' : 'Sign-up failed'));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="auth-page">
      <form className="auth-card" onSubmit={(event) => void handleSubmit(event)}>
        <div className="auth-card__brand">EEG-AI</div>
        <h1 className="auth-card__title">{mode === 'login' ? 'Sign in' : 'Create an account'}</h1>

        <label className="auth-card__field">
          Username
          <input
            type="text"
            autoComplete="username"
            autoFocus
            value={username}
            onChange={(event) => setUsername(event.target.value)}
            required
          />
        </label>
        <label className="auth-card__field">
          Password
          <input
            type="password"
            autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            required
          />
        </label>
        {mode === 'register' && (
          <label className="auth-card__field">
            Repeat password
            <input
              type="password"
              autoComplete="new-password"
              value={confirmPassword}
              onChange={(event) => setConfirmPassword(event.target.value)}
              required
            />
          </label>
        )}

        {error && <p className="auth-card__error">{error}</p>}

        <button type="submit" className="auth-card__submit" disabled={submitting}>
          {submitting ? 'Please wait...' : mode === 'login' ? 'Sign in' : 'Create account'}
        </button>

        {allowRegistration && (
          <p className="auth-card__switch">
            {mode === 'login' ? 'No account yet?' : 'Already have an account?'}{' '}
            <button type="button" className="auth-card__link" onClick={() => switchMode(mode === 'login' ? 'register' : 'login')}>
              {mode === 'login' ? 'Create one' : 'Sign in'}
            </button>
          </p>
        )}
      </form>
    </div>
  );
}
