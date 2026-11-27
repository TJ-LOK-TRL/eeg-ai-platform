import { paradigmLabel, type DatasetCatalogEntry } from '../../shared/api/dataset';

// The dataset's facts, and where the work of its window/filter/channel params
// goes now that an experiment reads its recordings (the preprocessing).
export function DatasetFacts({ entry }: { entry: DatasetCatalogEntry }): JSX.Element {
  const moved = Object.entries(entry.moved_params ?? {});
  return (
    <>
      <dl className="dataset-info-panel__facts">
        <dt>Paradigm</dt>
        <dd>{paradigmLabel(entry.paradigm)}</dd>
        {entry.subjects && (
          <>
            <dt>Subjects</dt>
            <dd>{entry.subjects.length}</dd>
          </>
        )}
        {entry.sessions.length > 0 && (
          <>
            <dt>Sessions</dt>
            <dd>{entry.sessions.join(', ')}</dd>
          </>
        )}
        {Object.keys(entry.channels).length > 0 && (
          <>
            <dt>Channels</dt>
            <dd>{Object.entries(entry.channels).map(([type, count]) => `${type}: ${count}`).join(', ')}</dd>
          </>
        )}
        {entry.sfreq != null && (
          <>
            <dt>Native sampling rate</dt>
            <dd>{entry.sfreq} Hz</dd>
          </>
        )}
        {entry.classes.length > 0 && (
          <>
            <dt>Classes</dt>
            <dd>
              {entry.classes.length} ({entry.classes.join(', ')})
            </dd>
          </>
        )}
      </dl>
      {moved.length > 0 && (
        <p className="fragment-builder__message--muted">
          Window, filter and channels are set by the experiment&apos;s preprocessing:{' '}
          {moved.map(([param, where]) => `${param} → ${where}`).join('; ')}.
        </p>
      )}
    </>
  );
}
