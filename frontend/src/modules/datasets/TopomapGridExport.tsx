import { useEffect, useMemo, useRef, useState } from 'react';

import { getDatasetTopomapGrid, pollDatasetTopomapGrid, type DatasetTopomapGrid } from '../../shared/api/dataset';
import { SEQUENTIAL_HIGH, SEQUENTIAL_LOW } from '../../shared/chartColors';
import { ToggleChip } from '../../shared/components/ToggleChip';
import { TopomapCanvas } from '../../shared/components/TopomapCanvas';

interface TopomapGridExportProps {
  datasetName: string;
  subjects: number[] | null;
  classNames: string[];
  // Seeds the subject selection from whatever's currently picked in the
  // live topomap view above, so this panel starts in sync with it rather
  // than maintaining its own independent default.
  initialSubjects: number[];
  onClose: () => void;
}

type LoadState = { kind: 'idle' } | { kind: 'loading' } | { kind: 'error'; message: string } | { kind: 'done'; grid: DatasetTopomapGrid };

function parseNumberList(text: string): number[] {
  return text
    .split(',')
    .map((part) => Number(part.trim()))
    .filter((n) => Number.isFinite(n));
}

function downloadGridImage(grid: DatasetTopomapGrid, tileCanvases: Map<string, HTMLCanvasElement | null>, datasetName: string): void {
  const size = 120;
  const rowLabelWidth = 56;
  const colLabelHeight = 20;
  const gap = 6;
  const cols = grid.times.length;
  const rows = grid.subjects.length;
  const canvas = document.createElement('canvas');
  canvas.width = rowLabelWidth + cols * size + (cols - 1) * gap;
  canvas.height = colLabelHeight + rows * size + (rows - 1) * gap;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.fillStyle = '#242424';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.font = '11px Inter, system-ui, sans-serif';
  ctx.fillStyle = '#c3c2b7';
  ctx.textAlign = 'center';
  grid.times.forEach((t, ci) => {
    ctx.fillText(`t=${t}s`, rowLabelWidth + ci * (size + gap) + size / 2, 14);
  });
  ctx.textAlign = 'right';
  grid.subjects.forEach((subject, ri) => {
    ctx.fillText(`S${subject}`, rowLabelWidth - 8, colLabelHeight + ri * (size + gap) + size / 2 + 4);
  });
  grid.subjects.forEach((subject, ri) => {
    grid.times.forEach((_t, ci) => {
      const tileCanvas = tileCanvases.get(`${subject}-${ci}`);
      if (tileCanvas) ctx.drawImage(tileCanvas, rowLabelWidth + ci * (size + gap), colLabelHeight + ri * (size + gap));
    });
  });
  const link = document.createElement('a');
  link.download = `${datasetName}-topomap-grid.png`;
  link.href = canvas.toDataURL('image/png');
  link.click();
}

// Lets the user pick exactly which subjects/times/class to render, then
// fetches workers/datasets/analysis.py's topomap_grid (real data for every
// requested subject - not the single-subject sample the rest of the
// dashboard uses) and, in one action, composites the result into a
// downloadable PNG - modelled on a plain subjects-by-time-columns topomap
// figure.
export function TopomapGridExport({ datasetName, subjects, classNames, initialSubjects, onClose }: TopomapGridExportProps): JSX.Element {
  const allSubjects = useMemo(() => subjects ?? [], [subjects]);
  const [selectedSubjects, setSelectedSubjects] = useState<Set<number>>(() => new Set(initialSubjects));
  const [manualSubjectsText, setManualSubjectsText] = useState<string>(initialSubjects.join(', '));
  const [selectedClass, setSelectedClass] = useState<string>(classNames[0] ?? '');
  const [combined, setCombined] = useState<boolean>(false);
  const [timesText, setTimesText] = useState<string>('0, 1, 2, 3');
  const [state, setState] = useState<LoadState>({ kind: 'idle' });

  const tileRefs = useRef<Map<string, HTMLCanvasElement | null>>(new Map());
  // Rendered tiles are hidden (see .topomap-grid-export__hidden-render) -
  // one click goes all the way from nothing to a downloaded file, so
  // there's no separate visible preview grid to keep in sync.
  const [downloadedKey, setDownloadedKey] = useState<string | null>(null);

  function toggleSubject(subject: number): void {
    setSelectedSubjects((prev) => {
      const next = new Set(prev);
      if (next.has(subject)) next.delete(subject);
      else next.add(subject);
      return next;
    });
  }

  async function runExport(): Promise<void> {
    const subjects = allSubjects.length > 0 ? [...selectedSubjects].sort((a, b) => a - b) : parseNumberList(manualSubjectsText);
    const times = parseNumberList(timesText);
    if (subjects.length === 0 || times.length === 0) {
      setState({ kind: 'error', message: 'Pick at least one subject and one time.' });
      return;
    }
    setState({ kind: 'loading' });
    try {
      const accepted = await getDatasetTopomapGrid(datasetName, subjects, times, combined ? null : selectedClass);
      const status = await pollDatasetTopomapGrid(accepted.task_id);
      if (status.status === 'SUCCESS' && status.result) {
        setState({ kind: 'done', grid: status.result });
      } else {
        setState({ kind: 'error', message: status.error ?? 'Failed to generate grid' });
      }
    } catch (err) {
      setState({ kind: 'error', message: err instanceof Error ? err.message : 'Failed to generate grid' });
    }
  }

  // Once a successful grid lands, the hidden tiles below mount and paint
  // (each TopomapCanvas's own effect runs before this one, in the same
  // commit) - this then composites and downloads right after, so one
  // button click goes all the way from nothing to a downloaded file.
  useEffect(() => {
    if (state.kind !== 'done') return;
    const key = `${state.grid.dataset}:${state.grid.subjects.join(',')}:${state.grid.times.join(',')}:${state.grid.class_name ?? ''}`;
    if (downloadedKey === key) return;
    downloadGridImage(state.grid, tileRefs.current, datasetName);
    setDownloadedKey(key);
  }, [state, downloadedKey, datasetName]);

  const domain: [number, number] = useMemo(() => {
    if (state.kind !== 'done') return [0, 1];
    const all = state.grid.subjects.flatMap((subject) =>
      state.grid.times
        .map((_, ti) => state.grid.values[String(subject)]?.[ti])
        .filter((v): v is number[] => v != null)
        .flatMap((v) => v),
    );
    return all.length > 0 ? [Math.min(...all), Math.max(...all)] : [0, 1];
  }, [state]);

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal-panel topomap-grid-export" onClick={(event) => event.stopPropagation()}>
        <div className="modal-panel__header">
          <strong>Export topomap grid</strong>
          <button type="button" onClick={onClose}>
            close
          </button>
        </div>

        <div className="topomap-grid-export__form">
          <div className="topomap-grid-export__field">
            <span className="topomap-grid-export__field-label">Class</span>
            <div className="topomap-grid-export__chips">
              {classNames.map((label) => (
                <ToggleChip
                  key={label}
                  label={label}
                  selected={!combined && selectedClass === label}
                  onClick={() => {
                    setCombined(false);
                    setSelectedClass(label);
                  }}
                />
              ))}
              <ToggleChip label="All classes (combined)" selected={combined} onClick={() => setCombined(true)} />
            </div>
          </div>

          <div className="topomap-grid-export__field">
            <span className="topomap-grid-export__field-label">Times (seconds, comma-separated)</span>
            <input type="text" value={timesText} onChange={(event) => setTimesText(event.target.value)} placeholder="0, 1, 2, 3" />
          </div>

          <div className="topomap-grid-export__field">
            <span className="topomap-grid-export__field-label">Subjects</span>
            {allSubjects.length > 0 ? (
              <div className="topomap-grid-export__chips">
                <button type="button" className="topomap-grid-export__bulk" onClick={() => setSelectedSubjects(new Set(allSubjects))}>
                  All
                </button>
                <button type="button" className="topomap-grid-export__bulk" onClick={() => setSelectedSubjects(new Set())}>
                  None
                </button>
                {allSubjects.map((subject) => (
                  <ToggleChip key={subject} label={String(subject)} selected={selectedSubjects.has(subject)} onClick={() => toggleSubject(subject)} />
                ))}
              </div>
            ) : (
              <input
                type="text"
                value={manualSubjectsText}
                onChange={(event) => setManualSubjectsText(event.target.value)}
                placeholder="Unknown subject count for this dataset - list them yourself, e.g. 1, 2, 3"
              />
            )}
          </div>
        </div>

        {state.kind === 'error' && <p className="fragment-builder__message--error">{state.message}</p>}
        {state.kind === 'loading' && (
          <p className="fragment-builder__message">Loading every selected subject's real data - this can take several minutes for many subjects.</p>
        )}
        {state.kind === 'done' && downloadedKey && <p className="fragment-builder__message">Downloaded.</p>}

        {/* Rendered off-screen purely so each tile's canvas exists to composite into the exported PNG - the download itself is the result the user sees. */}
        {state.kind === 'done' && (
          <div className="topomap-grid-export__hidden-render" aria-hidden="true">
            {state.grid.subjects.map((subject) =>
              state.grid.times.map((_, ti) => {
                const values = state.grid.values[String(subject)]?.[ti];
                if (!values) return null;
                return (
                  <TopomapCanvas
                    key={`${subject}-${ti}`}
                    ref={(node) => tileRefs.current.set(`${subject}-${ti}`, node)}
                    channelNames={state.grid.channel_names}
                    positions={state.grid.positions}
                    frames={[values]}
                    frameMidpoints={[0]}
                    currentTime={0}
                    domain={domain}
                    lowColor={SEQUENTIAL_LOW}
                    highColor={SEQUENTIAL_HIGH}
                    size={110}
                  />
                );
              }),
            )}
          </div>
        )}

        <div className="modal-panel__footer">
          <button type="button" onClick={() => void runExport()} disabled={state.kind === 'loading'}>
            {state.kind === 'loading' ? 'Exporting...' : 'Export'}
          </button>
        </div>
      </div>
    </div>
  );
}
