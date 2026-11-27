import { useEffect, useReducer } from 'react';

import type { BenchmarkCombinationResult, BenchmarkProgressEvent } from '../../shared/api/benchmark';
import { getRunProgress, runProgressWebSocketUrl, type RunStatus } from '../../shared/api/runs';
import { RunStatusBar, RunStatusFact, RunStatusMessage } from '../runs/RunStatusBar';

type PopupStatus = 'connecting' | 'loading' | 'running' | 'done' | 'error' | 'cancelled';

interface CombinationRow {
  key: string; // `${dataset}::${model}::${seed}`
  dataset: string;
  model: string;
  seed: number;
  status: 'running' | 'done' | 'failed';
  accuracyMean: number | null;
  accuracyStd: number | null;
  error: string | null;
}

interface PopupState {
  status: PopupStatus;
  errorMessage: string;
  total: number | null;
  currentDataset: string | null;
  rows: CombinationRow[]; // in first-seen order
}

interface BenchmarkProgressPopupProps {
  runId: number;
  // Set when reopening an already-finished run from history: its stored
  // status. Results are already known (passed in via results/resultsError,
  // straight from the run's permanent DB record) rather than depending on
  // the live WebSocket or Redis's own 1-hour progress-history TTL, which may
  // well have already expired by the time someone revisits an old run.
  finishedStatus?: RunStatus;
  results?: BenchmarkCombinationResult[] | null;
  resultsError?: string;
  onClose: () => void;
  // Stops the run, queued or running.
  onCancel: () => void;
}

const initialState: PopupState = { status: 'connecting', errorMessage: '', total: null, currentDataset: null, rows: [] };

function rowKey(dataset: string, model: string, seed: number): string {
  return `${dataset}::${model}::${seed}`;
}

function applyEvent(state: PopupState, event: BenchmarkProgressEvent): PopupState {
  // Once a terminal event lands, freeze everything else - a slower-resolving
  // backfill fetch racing the live WebSocket must never re-apply state after
  // that point (same guard as TrainingProgressPopup's own reducer).
  if (state.status === 'done' || state.status === 'error' || state.status === 'cancelled') return state;

  switch (event.type) {
    case 'loading':
      return state.status === 'connecting' ? { ...state, status: 'loading' } : state;
    case 'benchmark_start':
      return { ...state, status: 'running', total: event.total };
    case 'dataset_start':
      return { ...state, status: 'running', currentDataset: event.dataset };
    case 'combination_start': {
      const key = rowKey(event.dataset, event.model, event.seed);
      if (state.rows.some((r) => r.key === key)) return state;
      const row: CombinationRow = {
        key,
        dataset: event.dataset,
        model: event.model,
        seed: event.seed,
        status: 'running',
        accuracyMean: null,
        accuracyStd: null,
        error: null,
      };
      return { ...state, status: 'running', rows: [...state.rows, row] };
    }
    case 'combination_end': {
      const key = rowKey(event.dataset, event.model, event.seed);
      const idx = state.rows.findIndex((r) => r.key === key && r.status === 'running');
      if (idx === -1) return state;
      const rows = [...state.rows];
      rows[idx] = {
        ...rows[idx],
        status: event.failed ? 'failed' : 'done',
        accuracyMean: event.accuracy_mean,
        accuracyStd: event.accuracy_std,
        error: event.error,
      };
      return { ...state, rows };
    }
    case 'dataset_end':
      return state;
    case 'done':
      return { ...state, status: 'done' };
    case 'error':
      return { ...state, status: 'error', errorMessage: event.message };
    case 'cancelled':
      return { ...state, status: 'cancelled' };
    default:
      return state;
  }
}

function reducer(state: PopupState, events: BenchmarkProgressEvent[]): PopupState {
  return events.reduce(applyEvent, state);
}

function fmtPct(value: number | null): string {
  return value === null ? '-' : `${(value * 100).toFixed(1)}%`;
}

function CombinationFacts({ completed, total, failed }: { completed: number; total: number | null; failed: number }): JSX.Element {
  return (
    <>
      <RunStatusFact label="Combinations">
        {completed}/{total ?? '?'}
      </RunStatusFact>
      {failed > 0 && <RunStatusFact label="Failed">{failed}</RunStatusFact>}
    </>
  );
}

export function BenchmarkProgressPopup({
  runId,
  finishedStatus,
  results,
  resultsError,
  onClose,
  onCancel,
}: BenchmarkProgressPopupProps): JSX.Element {
  const historical = finishedStatus !== undefined;
  const [state, dispatch] = useReducer(reducer, initialState);

  useEffect(() => {
    // A historical run's outcome is already known from the DB (results
    // prop) - no need to connect live, and Redis's own progress-history key
    // (1-hour TTL) may well have already expired for an old run anyway.
    if (historical) return;

    let closedByUnmount = false;
    const ws = new WebSocket(runProgressWebSocketUrl(runId));

    ws.onmessage = (message) => {
      dispatch([JSON.parse(message.data as string) as BenchmarkProgressEvent]);
    };

    getRunProgress<BenchmarkProgressEvent>(runId)
      .then((history) => {
        if (closedByUnmount) return;
        dispatch(history);
      })
      .catch(() => {
        // Backfill is best-effort - live WS messages still drive the view.
      });

    return () => {
      closedByUnmount = true;
      ws.close();
    };
  }, [runId, historical]);

  const historicalRows: CombinationRow[] = (results ?? []).map((r) => ({
    key: rowKey(r.dataset_name, r.model_name, r.seed),
    dataset: r.dataset_name,
    model: r.model_name,
    seed: r.seed,
    status: r.error ? 'failed' : 'done',
    accuracyMean: r.accuracy_mean,
    accuracyStd: r.accuracy_std,
    error: r.error,
  }));

  const status: PopupStatus = historical ? (resultsError ? 'error' : results ? 'done' : 'loading') : state.status;
  const errorMessage = historical ? (resultsError ?? '') : state.errorMessage;
  const total = historical ? historicalRows.length || null : state.total;
  const currentDataset = historical ? null : state.currentDataset;
  const rows = historical ? historicalRows : state.rows;

  const isLive = !historical && (status === 'connecting' || status === 'loading' || status === 'running');
  const completed = rows.filter((r) => r.status !== 'running').length;
  const failed = rows.filter((r) => r.status === 'failed').length;
  const progressPct = total ? Math.round((completed / total) * 100) : 0;
  const running = rows.find((r) => r.status === 'running') ?? null;

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal-panel benchmark-progress-popup" onClick={(event) => event.stopPropagation()}>
        <div className="modal-panel__header">
          <strong>Benchmark progress</strong>
          <button type="button" onClick={onClose}>
            close
          </button>
        </div>

        {finishedStatus !== undefined ? (
          <RunStatusBar phase={finishedStatus}>
            {results ? (
              <CombinationFacts completed={completed} total={total} failed={failed} />
            ) : resultsError ? (
              <RunStatusMessage tone="error">{resultsError}</RunStatusMessage>
            ) : (
              <RunStatusMessage>{finishedStatus === 'cancelled' ? 'Stopped before it finished - no results.' : 'Loading results...'}</RunStatusMessage>
            )}
          </RunStatusBar>
        ) : (
          <RunStatusBar phase={status}>
            {status === 'connecting' && <RunStatusMessage>Waiting for a worker...</RunStatusMessage>}
            {status === 'loading' && <RunStatusMessage>Loading the first dataset...</RunStatusMessage>}
            {status === 'running' && (
              <>
                <CombinationFacts completed={completed} total={total} failed={failed} />
                {running && (
                  <RunStatusFact label="Now">
                    {running.model} on {running.dataset} (seed {running.seed})
                  </RunStatusFact>
                )}
                {!running && currentDataset && <RunStatusFact label="Loading">{currentDataset}</RunStatusFact>}
              </>
            )}
            {status === 'done' && <CombinationFacts completed={completed} total={total} failed={failed} />}
            {status === 'cancelled' && <RunStatusMessage>Stopped on request.</RunStatusMessage>}
            {status === 'error' && <RunStatusMessage tone="error">{errorMessage}</RunStatusMessage>}
          </RunStatusBar>
        )}

        {total !== null && (
          <span className="horizontal-bars__track benchmark-progress-popup__bar-track">
            <span className="horizontal-bars__fill" style={{ width: `${progressPct}%`, backgroundColor: '#646cff' }} />
          </span>
        )}

        <div className="benchmark-progress-popup__table-wrap results-table-wrap">
          <table className="results-table">
            <thead>
              <tr>
                <th>Dataset</th>
                <th>Model</th>
                <th>Seed</th>
                <th>Status</th>
                <th className="results-table__highlight-col">Accuracy</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.key}>
                  <td>{row.dataset}</td>
                  <td>{row.model}</td>
                  <td>{row.seed}</td>
                  <td>
                    {row.status === 'running' && <span className="fragment-builder__message">running...</span>}
                    {row.status === 'done' && <span className="fragment-builder__message">ok</span>}
                    {row.status === 'failed' && <span className="fragment-builder__message--error" title={row.error ?? undefined}>error</span>}
                  </td>
                  <td className="results-table__highlight-col">
                    {row.status === 'done' ? `${fmtPct(row.accuracyMean)} ± ${fmtPct(row.accuracyStd)}` : '-'}
                  </td>
                </tr>
              ))}
              {rows.length === 0 && (
                <tr>
                  <td colSpan={5} className="fragment-builder__message--muted">
                    {historical ? (resultsError ? '' : 'loading results...') : 'waiting for the first combination...'}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        <div className="modal-panel__footer">
          <button type="button" className="btn-cancel" onClick={onCancel} disabled={!isLive}>
            Cancel
          </button>
          <button type="button" onClick={onClose}>
            {isLive ? 'Run in background' : 'Close'}
          </button>
        </div>
      </div>
    </div>
  );
}
