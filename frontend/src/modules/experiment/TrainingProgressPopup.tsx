import { useEffect, useReducer, useState } from 'react';

import { Dropdown, type DropdownOption } from '../../shared/components/Dropdown';
import { LineChart } from '../../shared/components/LineChart';
import type { EvaluationResultData, TrainingProgressEvent } from '../../shared/api/experiment';
import { getRunProgress, runProgressWebSocketUrl, type RunStatus } from '../../shared/api/runs';
import { RunStatusBar, RunStatusFact, RunStatusMessage } from '../runs/RunStatusBar';
import { SearchChoicesTable } from './SearchChoicesTable';

type PopupStatus = 'connecting' | 'loading' | 'running' | 'done' | 'error' | 'cancelled';
type SelectedView = 'live' | 'final' | number;
type ViewOptionValue = 'live' | 'final' | `subject-${number}`;

interface TrainingProgressPopupProps {
  runId: number;
  results: EvaluationResultData[] | null;
  resultsError: string;
  // Set when reopening an already-finished run from history: its stored
  // status. The outcome is already known (passed in via results/resultsError),
  // so there is no live 'done' event to wait for to unlock the Final view.
  // The WebSocket/backfill still connect as normal underneath - a
  // sufficiently recent run's per-subject epoch charts are still worth
  // showing if Redis hasn't expired them yet, this just skips the "wait for
  // done" gate.
  finishedStatus?: RunStatus;
  onClose: () => void;
  onCancel: () => void;
}

interface EpochPoint {
  step: number;
  epoch: number;
  n_epochs: number;
  train_loss: number | null;
  train_acc: number | null;
  val_loss: number | null;
  val_acc: number | null;
}

interface SubjectBucket {
  subjectId: number;
  subjectIndex: number;
  epochs: EpochPoint[];
  // Exact accuracy from the evaluator's own held-out prediction (subject_end
  // hook), not an epoch-level proxy - null until that subject actually
  // finishes.
  accuracy: number | null;
}

interface PopupState {
  status: PopupStatus;
  errorMessage: string;
  subjects: SubjectBucket[];
  nSubjects: number | null;
}

const initialState: PopupState = { status: 'connecting', errorMessage: '', subjects: [], nSubjects: null };

function applyEvent(state: PopupState, event: TrainingProgressEvent): PopupState {
  // Once a terminal event lands, freeze everything else - a slower-resolving
  // backfill fetch racing the live WebSocket must never re-apply state after
  // that point.
  if (state.status === 'done' || state.status === 'error' || state.status === 'cancelled') return state;

  switch (event.type) {
    case 'loading':
      return state.status === 'connecting' ? { ...state, status: 'loading' } : state;
    case 'subject_start': {
      const exists = state.subjects.some((s) => s.subjectIndex === event.subject_index);
      if (exists) return state;
      return {
        ...state,
        status: 'running',
        nSubjects: event.n_subjects,
        subjects: [...state.subjects, { subjectId: event.subject_id, subjectIndex: event.subject_index, epochs: [], accuracy: null }],
      };
    }
    case 'epoch': {
      if (state.subjects.length === 0) return state;
      const lastIdx = state.subjects.length - 1;
      const last = state.subjects[lastIdx];
      if (last.epochs.some((e) => e.step === event.step)) return state;
      const updatedLast: SubjectBucket = { ...last, epochs: [...last.epochs, event] };
      return { ...state, status: 'running', subjects: [...state.subjects.slice(0, lastIdx), updatedLast] };
    }
    case 'subject_end': {
      const idx = state.subjects.findIndex((s) => s.subjectId === event.subject_id && s.accuracy === null);
      if (idx === -1) return state;
      const subjects = [...state.subjects];
      subjects[idx] = { ...subjects[idx], accuracy: event.accuracy };
      return { ...state, subjects };
    }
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

function reducer(state: PopupState, events: TrainingProgressEvent[]): PopupState {
  return events.reduce(applyEvent, state);
}

function fmt(value: number | null): string {
  return value === null ? '-' : value.toFixed(4);
}

function fmtPct(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

function toOptionValue(view: SelectedView): ViewOptionValue {
  if (view === 'live' || view === 'final') return view;
  return `subject-${view}`;
}

function fromOptionValue(value: ViewOptionValue): SelectedView {
  if (value === 'live' || value === 'final') return value;
  return Number(value.slice('subject-'.length));
}

// Each evaluation's mean accuracy across subjects, e.g. 'intra subject 50.0% ± 0.0%'.
function ResultFacts({ results }: { results: EvaluationResultData[] }): JSX.Element {
  return (
    <>
      {results.map((result) => (
        <RunStatusFact key={result.evaluation} label={result.evaluation.replace(/_/g, ' ')}>
          {fmtPct(result.accuracy_mean)} ± {fmtPct(result.accuracy_std)}
        </RunStatusFact>
      ))}
    </>
  );
}

export function TrainingProgressPopup({
  runId,
  results,
  resultsError,
  finishedStatus,
  onClose,
  onCancel,
}: TrainingProgressPopupProps): JSX.Element {
  const historical = finishedStatus !== undefined;
  // Backfill/WS still populate subjects (for per-subject epoch charts) even
  // in historical mode if Redis hasn't expired that run's events yet - only
  // the "what does the bar/Cancel button show" judgment below is driven by
  // the already-known results prop instead of waiting for a live 'done'
  // that, for a run that finished in the past, is never coming.
  const [state, dispatch] = useReducer(reducer, initialState);
  const [selectedView, setSelectedView] = useState<SelectedView>(historical ? 'final' : 'live');

  useEffect(() => {
    let closedByUnmount = false;
    const ws = new WebSocket(runProgressWebSocketUrl(runId));

    ws.onmessage = (message) => {
      dispatch([JSON.parse(message.data as string) as TrainingProgressEvent]);
    };

    getRunProgress<TrainingProgressEvent>(runId)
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
  }, [runId]);

  useEffect(() => {
    // The payoff moment - once the whole run is done, jump straight to the
    // final summary rather than leaving the user parked on whichever
    // subject happened to be selected. They can still pick an old subject
    // afterwards.
    if (state.status === 'done') setSelectedView('final');
  }, [state.status]);

  const { subjects, nSubjects, status, errorMessage } = state;
  const isLive = !historical && (status === 'connecting' || status === 'loading' || status === 'running');
  const completed = subjects.filter((s) => s.accuracy !== null);
  const liveAvgAcc =
    completed.length === 0 ? null : completed.reduce((sum, s) => sum + (s.accuracy as number), 0) / completed.length;
  const currentSubject = subjects[subjects.length - 1] ?? null;

  const displayedBucket: SubjectBucket | null =
    selectedView === 'final'
      ? null
      : selectedView === 'live'
        ? currentSubject
        : (subjects.find((s) => s.subjectIndex === selectedView) ?? null);
  const displayedEpochs = displayedBucket?.epochs ?? [];
  const latest = displayedEpochs[displayedEpochs.length - 1] ?? null;

  const viewOptions: DropdownOption<ViewOptionValue>[] = [
    ...(isLive && currentSubject ? [{ value: 'live' as ViewOptionValue, label: `Live (subject ${currentSubject.subjectId})`, badge: true }] : []),
    ...subjects.map((bucket) => ({
      value: `subject-${bucket.subjectIndex}` as ViewOptionValue,
      label: `Subject ${bucket.subjectId}${isLive && bucket.subjectIndex === subjects.length ? ' (training)' : ''}`,
    })),
    ...(status === 'done' || results ? [{ value: 'final' as ViewOptionValue, label: 'Final results' }] : []),
  ];

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal-panel training-progress-popup" onClick={(event) => event.stopPropagation()}>
        <div className="modal-panel__header">
          <strong>Training progress</strong>
          <button type="button" onClick={onClose}>
            close
          </button>
        </div>

        <div className="training-progress-popup__global-bar">
          {finishedStatus !== undefined ? (
            <RunStatusBar phase={finishedStatus}>
              {results ? (
                <ResultFacts results={results} />
              ) : resultsError ? (
                <RunStatusMessage tone="error">{resultsError}</RunStatusMessage>
              ) : (
                <RunStatusMessage>{finishedStatus === 'cancelled' ? 'Stopped before it finished - no results.' : 'Loading results...'}</RunStatusMessage>
              )}
            </RunStatusBar>
          ) : (
            <RunStatusBar phase={status}>
              {status === 'connecting' && <RunStatusMessage>Waiting for a worker...</RunStatusMessage>}
              {status === 'loading' && <RunStatusMessage>Loading the dataset...</RunStatusMessage>}
              {status === 'running' && currentSubject && (
                <>
                  <RunStatusFact label="Subject">
                    {currentSubject.subjectId} ({currentSubject.subjectIndex}/{nSubjects ?? '?'})
                  </RunStatusFact>
                  <RunStatusFact label="Completed">{completed.length}</RunStatusFact>
                  {liveAvgAcc !== null && <RunStatusFact label="Avg acc so far">{fmtPct(liveAvgAcc)}</RunStatusFact>}
                </>
              )}
              {status === 'done' && (results ? <ResultFacts results={results} /> : <RunStatusMessage>Finalizing results...</RunStatusMessage>)}
              {status === 'cancelled' && <RunStatusMessage>Stopped on request.</RunStatusMessage>}
              {status === 'error' && <RunStatusMessage tone="error">{errorMessage}</RunStatusMessage>}
            </RunStatusBar>
          )}
        </div>

        {subjects.length > 0 && (
          <div className="training-progress-popup__view-select">
            <Dropdown
              value={toOptionValue(selectedView)}
              options={viewOptions}
              onChange={(value) => setSelectedView(fromOptionValue(value))}
            />
            {isLive && selectedView !== 'live' && (
              <button type="button" className="training-progress-popup__go-live" onClick={() => setSelectedView('live')}>
                ● go live
              </button>
            )}
          </div>
        )}

        {selectedView !== 'final' && (
          <>
            <div className="training-progress-popup__stats">
              <div>
                <span className="training-progress-popup__stat-label">train loss</span>
                <span className="training-progress-popup__stat-value">{fmt(latest?.train_loss ?? null)}</span>
              </div>
              <div>
                <span className="training-progress-popup__stat-label">train acc</span>
                <span className="training-progress-popup__stat-value">{fmt(latest?.train_acc ?? null)}</span>
              </div>
              <div>
                <span className="training-progress-popup__stat-label">val loss</span>
                <span className="training-progress-popup__stat-value">{fmt(latest?.val_loss ?? null)}</span>
              </div>
              <div>
                <span className="training-progress-popup__stat-label">val acc</span>
                <span className="training-progress-popup__stat-value">{fmt(latest?.val_acc ?? null)}</span>
              </div>
            </div>

            <div className="training-progress-popup__charts">
              <div>
                <h4>Loss</h4>
                <LineChart
                  height={220}
                  xLabel="epoch"
                  series={[
                    {
                      name: 'train_loss',
                      color: '#3987e5',
                      points: displayedEpochs.filter((e) => e.train_loss !== null).map((e) => ({ x: e.epoch, y: e.train_loss as number })),
                    },
                    {
                      name: 'val_loss',
                      color: '#199e70',
                      points: displayedEpochs.filter((e) => e.val_loss !== null).map((e) => ({ x: e.epoch, y: e.val_loss as number })),
                    },
                  ]}
                />
              </div>
              <div>
                <h4>Accuracy</h4>
                <LineChart
                  height={220}
                  xLabel="epoch"
                  series={[
                    {
                      name: 'train_acc',
                      color: '#3987e5',
                      points: displayedEpochs.filter((e) => e.train_acc !== null).map((e) => ({ x: e.epoch, y: e.train_acc as number })),
                    },
                    {
                      name: 'val_acc',
                      color: '#199e70',
                      points: displayedEpochs.filter((e) => e.val_acc !== null).map((e) => ({ x: e.epoch, y: e.val_acc as number })),
                    },
                  ]}
                />
              </div>
            </div>

            <div className="fragment-builder__message training-progress-popup__subject-final">
              {displayedBucket?.accuracy !== null && displayedBucket?.accuracy !== undefined
                ? `final test accuracy for this subject: ${fmtPct(displayedBucket.accuracy)}`
                : ' '}
            </div>
          </>
        )}

        {selectedView === 'final' && (
          <div className="training-progress-popup__results">
            {results ? (
              results.map((result) => <ResultCard key={result.evaluation} result={result} subjects={subjects} />)
            ) : resultsError ? (
              <span className="fragment-builder__message--error">{resultsError}</span>
            ) : (
              <span className="fragment-builder__message">finalizing results...</span>
            )}
          </div>
        )}

        <div className="modal-panel__footer">
          <button type="button" className="btn-cancel" onClick={onCancel} disabled={!isLive}>
            Cancel
          </button>
          <button type="button" onClick={onClose}>
            Close
          </button>
        </div>
      </div>
    </div>
  );
}

const METRIC_TOOLTIPS: Record<string, string> = {
  'balanced acc': 'Average recall across classes - like accuracy, but corrected for class imbalance.',
  'F1 macro': 'F1 score averaged equally across classes, regardless of how many samples each has.',
  'F1 weighted': 'F1 score averaged across classes, weighted by each class’s sample count.',
  kappa: "Cohen's kappa - agreement with the true labels, adjusted for chance. 0 = chance, 1 = perfect.",
  MCC: 'Matthews correlation coefficient - a balanced score even with imbalanced classes. -1 to 1, 0 = random.',
  'chance level': 'Accuracy expected from random guessing alone (1 / number of classes).',
};

function MetricStat({ label, value }: { label: string; value: string }): JSX.Element {
  return (
    <div className="metric-tip" data-tooltip={METRIC_TOOLTIPS[label]}>
      <span className="training-progress-popup__stat-label">{label}</span>
      <span className="training-progress-popup__stat-value">{value}</span>
    </div>
  );
}

function ResultCard({ result, subjects }: { result: EvaluationResultData; subjects: SubjectBucket[] }): JSX.Element {
  const metrics = result.metrics;
  const chanceLevel = metrics ? 1 / metrics.classes.length : null;

  const rows = Object.entries(result.per_subject)
    .map(([subjectIdStr, testAcc]) => {
      const subjectId = Number(subjectIdStr);
      const bucket = subjects.find((s) => s.subjectId === subjectId);
      const lastEpoch = bucket ? bucket.epochs[bucket.epochs.length - 1] : undefined;
      return {
        subjectId,
        trainLoss: lastEpoch?.train_loss ?? null,
        trainAcc: lastEpoch?.train_acc ?? null,
        valLoss: lastEpoch?.val_loss ?? null,
        valAcc: lastEpoch?.val_acc ?? null,
        testAcc,
      };
    })
    .sort((a, b) => a.subjectId - b.subjectId);

  const [copied, setCopied] = useState<boolean>(false);

  function handleCopy(): void {
    const header = ['Subject', 'Train loss', 'Train acc', 'Val loss', 'Val acc', 'Test acc'];
    const lines = rows.map((row) =>
      [row.subjectId, fmt(row.trainLoss), fmt(row.trainAcc), fmt(row.valLoss), fmt(row.valAcc), fmtPct(row.testAcc)].join('\t'),
    );
    void navigator.clipboard.writeText([header.join('\t'), ...lines].join('\n')).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1200);
    });
  }

  return (
    <div className="result-card">
      <div className="result-card__label">
        {result.evaluation} · {result.split_type}
      </div>
      <div className="result-card__value">{fmtPct(result.accuracy_mean)}</div>
      <div className="result-card__delta">
        ± {fmtPct(result.accuracy_std)} across {rows.length} subject{rows.length === 1 ? '' : 's'}
      </div>

      {metrics && (
        <div className="training-progress-popup__stats training-progress-popup__stats--wrap">
          <MetricStat label="balanced acc" value={fmtPct(metrics.balanced_accuracy)} />
          <MetricStat label="F1 macro" value={metrics.f1_macro.toFixed(3)} />
          <MetricStat label="F1 weighted" value={metrics.f1_weighted.toFixed(3)} />
          <MetricStat label="kappa" value={metrics.kappa.toFixed(3)} />
          <MetricStat label="MCC" value={metrics.mcc.toFixed(3)} />
          {chanceLevel !== null && <MetricStat label="chance level" value={fmtPct(chanceLevel)} />}
        </div>
      )}

      {rows.length > 0 && (
        <>
          <div className="results-table-toolbar">
            <span className="results-table-toolbar__label">per-subject breakdown</span>
            <button type="button" className="results-table__copy-btn" onClick={handleCopy} title="Copy table">
              {copied ? (
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2}>
                  <polyline points="20 6 9 17 4 12" />
                </svg>
              ) : (
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2}>
                  <rect x="9" y="9" width="12" height="12" rx="2" />
                  <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
                </svg>
              )}
            </button>
          </div>
          <div className="results-table-wrap">
            <table className="results-table">
              <thead>
                <tr>
                  <th>Subject</th>
                  <th>Train loss</th>
                  <th>Train acc</th>
                  <th>Val loss</th>
                  <th>Val acc</th>
                  <th className="results-table__highlight-col">Test acc</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.subjectId}>
                    <td>{row.subjectId}</td>
                    <td>{fmt(row.trainLoss)}</td>
                    <td>{fmt(row.trainAcc)}</td>
                    <td>{fmt(row.valLoss)}</td>
                    <td>{fmt(row.valAcc)}</td>
                    <td className="results-table__highlight-col">{fmtPct(row.testAcc)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      <SearchChoicesTable subjects={Object.values(result.per_subject_results ?? {})} />
    </div>
  );
}
