import type { ReactNode } from 'react';

import type { RunStatus } from '../../shared/api/runs';

// A run's stored status, or one of the two moments before a progress popup
// has heard anything from it.
export type RunStatusBarPhase = 'connecting' | 'loading' | RunStatus;

const PHASES: Record<RunStatusBarPhase, { label: string; badge: RunStatus }> = {
  connecting: { label: 'Connecting', badge: 'queued' },
  loading: { label: 'Loading', badge: 'queued' },
  queued: { label: 'Queued', badge: 'queued' },
  running: { label: 'Running', badge: 'running' },
  done: { label: 'Done', badge: 'done' },
  error: { label: 'Failed', badge: 'error' },
  cancelled: { label: 'Cancelled', badge: 'cancelled' },
  interrupted: { label: 'Interrupted', badge: 'interrupted' },
};

// The strip at the top of a progress popup: the run's status as the same
// badge the history uses, then what is happening or how it ended.
export function RunStatusBar({ phase, children }: { phase: RunStatusBarPhase; children?: ReactNode }): JSX.Element {
  const { label, badge } = PHASES[phase];
  return (
    <div className="run-status-bar">
      <span className={`status-badge status-badge--${badge}`}>{label}</span>
      <div className="run-status-bar__detail">{children}</div>
    </div>
  );
}

export function RunStatusFact({ label, children }: { label: string; children: ReactNode }): JSX.Element {
  return (
    <span className="run-status-bar__fact">
      <span className="run-status-bar__label">{label}</span>
      <span className="run-status-bar__value">{children}</span>
    </span>
  );
}

export function RunStatusMessage({ tone = 'muted', children }: { tone?: 'muted' | 'error'; children: ReactNode }): JSX.Element {
  return <span className={`run-status-bar__message run-status-bar__message--${tone}`}>{children}</span>;
}
