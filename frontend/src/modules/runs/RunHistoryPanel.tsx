import { useEffect, useState } from 'react';

import { apiErrorMessage } from '../../shared/api/client';
import {
  cancelRun,
  deleteRun,
  getRun,
  getRunConfig,
  isRunFinished,
  listRuns,
  waitForRun,
  type RunConfig,
  type RunKind,
  type RunStatus,
  type RunSummary,
} from '../../shared/api/runs';
import { TextModal } from '../../shared/components/TextModal';

// What a kind's progress popup needs to show one run - live while it's in
// flight, or its stored outcome once finished.
export interface RunProgressView<TResult> {
  runId: number;
  // The stored status of a run that had already finished when opened (null
  // while it is still in flight): its outcome comes from `results`/
  // `resultsError` (permanent), not from live progress events (which Redis
  // only keeps for an hour).
  finishedStatus: RunStatus | null;
  results: TResult[] | null;
  resultsError: string;
  onClose: () => void;
  // Stops the run, of any kind, while it is queued or running.
  onCancel: () => void;
}

interface PopupState<TResult> {
  runId: number;
  finishedStatus: RunStatus | null;
  results: TResult[] | null;
  resultsError: string;
}

interface ExpandedResult {
  title: string;
  text: string;
}

interface RunHistoryPanelProps<TResult> {
  kind: RunKind;
  title: string;
  // Column header for what each run was launched from ("Experiment", ...).
  sourceLabel: string;
  emptyMessage: string;
  // Opens the saved experiment/benchmark a run was launched from.
  onOpenSource: (sourceId: number) => void;
  // Opens what a run ran (kept with it) as a new unsaved copy, and the button's tooltip.
  onOpenRunConfig: (run: RunConfig) => void;
  openRunConfigTitle: string;
  renderProgress: (view: RunProgressView<TResult>) => JSX.Element;
  onClose: () => void;
}

// Error messages in particular can run to hundreds of characters (a full
// exception message) - past this length the cell truncates with an ellipsis
// and a "read more" link instead of pushing every column after it far off
// to the right.
const RESULT_TRUNCATE_THRESHOLD = 40;

function resultText(run: RunSummary): string {
  if (run.accuracy_summary) return run.accuracy_summary;
  if (run.status === 'error' || run.status === 'interrupted') return run.error_message ?? '';
  return '-';
}

function sourceId(run: RunSummary): number | null {
  return run.kind === 'experiment' ? run.experiment_id : run.benchmark_id;
}

// The run history of one kind (experiments or benchmarks): status, result
// summary, a progress/results popup per run, cancel (while queued or
// running), delete.
export function RunHistoryPanel<TResult>({
  kind,
  title,
  sourceLabel,
  emptyMessage,
  onOpenSource,
  onOpenRunConfig,
  openRunConfigTitle,
  renderProgress,
  onClose,
}: RunHistoryPanelProps<TResult>): JSX.Element {
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string>('');
  const [popup, setPopup] = useState<PopupState<TResult> | null>(null);
  const [expandedResult, setExpandedResult] = useState<ExpandedResult | null>(null);

  async function refresh(): Promise<void> {
    try {
      setRuns(await listRuns(kind));
      setError('');
    } catch (err) {
      setError(apiErrorMessage(err, 'Failed to load history'));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void refresh();
    // Loaded once per opening of the panel - `kind` is fixed for its lifetime.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function patchPopup(runId: number, patch: Partial<PopupState<TResult>>): void {
    setPopup((prev) => (prev?.runId === runId ? { ...prev, ...patch } : prev));
  }

  function handleOpenPopup(run: RunSummary): void {
    if (!isRunFinished(run.status)) {
      setPopup({ runId: run.id, finishedStatus: null, results: null, resultsError: '' });
      waitForRun<TResult>(run.id)
        .then((finished) => {
          if (finished.status === 'done') patchPopup(run.id, { results: finished.results });
          else patchPopup(run.id, { resultsError: finished.error_message ?? `Run ${finished.status}` });
          void refresh();
        })
        .catch(() => {
          // The popup keeps showing whatever live progress the WebSocket delivered.
        });
      return;
    }

    setPopup({ runId: run.id, finishedStatus: run.status, results: null, resultsError: '' });
    getRun<TResult>(run.id)
      .then((detail) => patchPopup(run.id, { results: detail.results, resultsError: detail.error_message ?? '' }))
      .catch(() => patchPopup(run.id, { resultsError: 'Failed to load results' }));
  }

  async function handleOpenRunConfig(run: RunSummary): Promise<void> {
    try {
      onOpenRunConfig(await getRunConfig(run.id));
    } catch (err) {
      setError(apiErrorMessage(err, 'Failed to load what the run ran'));
    }
  }

  async function cancel(runId: number): Promise<void> {
    try {
      await cancelRun(runId);
      void refresh();
    } catch (err) {
      setError(apiErrorMessage(err, 'Failed to cancel run'));
    }
  }

  function handleCancel(run: RunSummary): void {
    if (!window.confirm(`Cancel "${run.name}"? It stops now and keeps no results.`)) return;
    void cancel(run.id);
  }

  async function handleDelete(run: RunSummary): Promise<void> {
    if (!window.confirm(`Delete "${run.name}" from history? This can't be undone.`)) return;
    try {
      await deleteRun(run.id);
      void refresh();
    } catch (err) {
      setError(apiErrorMessage(err, 'Failed to delete run'));
    }
  }

  return (
    <>
      <div className="modal-overlay" onClick={onClose}>
        <div className="modal-panel history-panel" onClick={(event) => event.stopPropagation()}>
          <div className="modal-panel__header">
            <strong>{title}</strong>
            <button type="button" onClick={onClose}>
              close
            </button>
          </div>

          {loading && <p>Loading...</p>}
          {error && <p className="fragment-builder__message--error">{error}</p>}
          {!loading && !error && runs.length === 0 && <p>{emptyMessage}</p>}

          {!loading && !error && runs.length > 0 && (
            <div className="history-table-wrap">
              <table className="results-table history-table">
                <thead>
                  <tr>
                    <th>{sourceLabel}</th>
                    <th>Status</th>
                    <th>Result</th>
                    <th>Started</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {runs.map((run) => {
                    const source: number | null = sourceId(run);
                    const result: string = resultText(run);
                    return (
                      <tr key={run.id}>
                        <td>
                          {source !== null ? (
                            <button
                              type="button"
                              className="history-table__name-btn"
                              title={`Open this ${sourceLabel.toLowerCase()}`}
                              onClick={() => onOpenSource(source)}
                            >
                              {run.name}
                            </button>
                          ) : (
                            <span title={`The source ${sourceLabel.toLowerCase()} no longer exists`}>{run.name}</span>
                          )}
                        </td>
                        <td>
                          <span className={`status-badge status-badge--${run.status}`}>{run.status}</span>
                        </td>
                        <td>
                          <span className="history-table__result-cell">
                            <span className="history-table__result-text">{result}</span>
                            {result.length > RESULT_TRUNCATE_THRESHOLD && (
                              <button
                                type="button"
                                className="history-table__details-link"
                                onClick={() => setExpandedResult({ title: `${run.name} - result`, text: result })}
                              >
                                read more
                              </button>
                            )}
                          </span>
                        </td>
                        <td>{new Date(run.created_at).toLocaleString()}</td>
                        <td className="history-table__actions">
                          <button type="button" className="history-table__icon-btn" title="View progress" onClick={() => handleOpenPopup(run)}>
                            <ChartIcon />
                          </button>
                          <button
                            type="button"
                            className="history-table__icon-btn"
                            disabled={!run.has_config}
                            title={run.has_config ? openRunConfigTitle : 'Started before runs kept what they ran'}
                            onClick={() => void handleOpenRunConfig(run)}
                          >
                            <OpenCopyIcon />
                          </button>
                          <button
                            type="button"
                            className="history-table__icon-btn history-table__icon-btn--danger"
                            disabled={isRunFinished(run.status)}
                            title={isRunFinished(run.status) ? 'Already finished' : 'Cancel'}
                            onClick={() => handleCancel(run)}
                          >
                            <StopIcon />
                          </button>
                          <button
                            type="button"
                            className="history-table__icon-btn history-table__icon-btn--danger"
                            title="Delete"
                            onClick={() => void handleDelete(run)}
                          >
                            <TrashIcon />
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      {popup &&
        renderProgress({
          runId: popup.runId,
          finishedStatus: popup.finishedStatus,
          results: popup.results,
          resultsError: popup.resultsError,
          onClose: () => setPopup(null),
          onCancel: () => void cancel(popup.runId),
        })}

      {expandedResult && <TextModal title={expandedResult.title} text={expandedResult.text} onClose={() => setExpandedResult(null)} />}
    </>
  );
}

function ChartIcon(): JSX.Element {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round">
      <line x1="18" y1="20" x2="18" y2="10" />
      <line x1="12" y1="20" x2="12" y2="4" />
      <line x1="6" y1="20" x2="6" y2="14" />
    </svg>
  );
}

function OpenCopyIcon(): JSX.Element {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round">
      <rect x="9" y="9" width="13" height="13" rx="2" />
      <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
    </svg>
  );
}

function StopIcon(): JSX.Element {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round">
      <rect x="6" y="6" width="12" height="12" rx="1" />
    </svg>
  );
}

function TrashIcon(): JSX.Element {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round">
      <path d="M3 6h18" />
      <path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
      <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />
    </svg>
  );
}
