import type { SubjectResult } from '../../shared/api/experiment';

// The engine's param_grid keys, read as <part>.<param>:
// clf__C -> classifier.C, kbestselector__k -> kbestselector.k.
function gridKey(stepParam: string): string {
  const [step, ...rest] = stepParam.split('__');
  if (rest.length === 0) return stepParam;
  return `${step === 'clf' ? 'classifier' : step}.${rest.join('__')}`;
}

function formatValue(value: unknown): string {
  return typeof value === 'number' && !Number.isInteger(value) ? value.toPrecision(3) : String(value);
}

function fmtPct(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

// What a searched classical model chose in each outer fold of each subject.
// Values that jump around between folds of one subject mean the search is
// fitting noise rather than finding a setting that works for that subject.
export function SearchChoicesTable({ subjects }: { subjects: SubjectResult[] }): JSX.Element | null {
  const rows = subjects
    .flatMap((subject) => (subject.folds ?? []).map((fold) => ({ subjectId: subject.subject_id, ...fold })))
    .filter((row) => row.fit_info.chosen && Object.keys(row.fit_info.chosen).length > 0)
    .sort((a, b) => a.subjectId - b.subjectId || a.fold - b.fold);
  if (rows.length === 0) return null;
  const keys = [...new Set(rows.flatMap((row) => Object.keys(row.fit_info.chosen ?? {})))].sort();

  return (
    <>
      <div className="results-table-toolbar">
        <span className="results-table-toolbar__label">chosen by the inner search, per fold</span>
      </div>
      <div className="results-table-wrap">
        <table className="results-table">
          <thead>
            <tr>
              <th>Subject</th>
              <th>Fold</th>
              {keys.map((key) => (
                <th key={key}>{gridKey(key)}</th>
              ))}
              <th>Inner score</th>
              <th className="results-table__highlight-col">Test acc</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={`${row.subjectId}-${row.fold}`}>
                <td>{row.subjectId}</td>
                <td>{row.fold + 1}</td>
                {keys.map((key) => (
                  <td key={key}>{key in (row.fit_info.chosen ?? {}) ? formatValue(row.fit_info.chosen?.[key]) : ''}</td>
                ))}
                <td>{row.fit_info.inner_score === undefined ? '' : fmtPct(row.fit_info.inner_score)}</td>
                <td className="results-table__highlight-col">{fmtPct(row.accuracy)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
