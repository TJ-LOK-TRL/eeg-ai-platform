import { useEffect, useState } from 'react';

import type { CatalogParam, WeightOptionsCatalog } from '../api/fragment';
import { NO_ISSUES, type IssueTargets } from '../configIssues';
import { IssueList } from './IssueList';
import type { TrainerCatalog } from '../api/trainer';
import { ParamsEditor } from './ParamsEditor';

interface ParamsPanelProps {
  // Changing this remounts the JSON/mode state - pass the id of whatever
  // node/spec is being edited so switching selection resets the panel.
  resetKey: string;
  title: string;
  facts?: JSX.Element | null;
  // Extra read/write fields rendered above the params editor (e.g. the
  // block "Type" field) that aren't part of the catalog params themselves.
  extraFields?: JSX.Element | null;
  catalogParams?: CatalogParam[];
  values: Record<string, unknown>;
  choiceOverrides?: Record<string, (string | number)[]>;
  contextVariables?: string[];
  trainerCatalog?: TrainerCatalog;
  // See ParamsEditor.
  callbacksAsList?: boolean;
  weightOptions?: WeightOptionsCatalog;
  // Params that may take several values to search (see ParamsEditor).
  gridSearch?: boolean;
  gridRanges?: boolean;
  // The engine's validation issues for what is being edited.
  issues?: IssueTargets;
  onValuesChange: (next: Record<string, unknown>) => void;
  onClose: () => void;
}

export function ParamsPanel({
  resetKey,
  title,
  facts,
  extraFields,
  catalogParams,
  values,
  choiceOverrides,
  contextVariables,
  trainerCatalog,
  callbacksAsList,
  weightOptions,
  gridSearch,
  gridRanges,
  issues = NO_ISSUES,
  onValuesChange,
  onClose,
}: ParamsPanelProps): JSX.Element {
  const [paramsText, setParamsText] = useState<string>(JSON.stringify(values, null, 2));
  const [parseError, setParseError] = useState<string>('');
  const [mode, setMode] = useState<'inputs' | 'json'>('inputs');
  const [isExpanded, setIsExpanded] = useState<boolean>(false);

  useEffect(() => {
    setParamsText(JSON.stringify(values, null, 2));
    setParseError('');
    // Only re-seed when the panel switches to a different target (resetKey) -
    // re-seeding on every `values` change would clobber in-progress JSON edits.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resetKey]);

  function switchToJson(): void {
    // Inputs mode writes straight to `values` without ever touching
    // paramsText, so without this the JSON view would keep showing a stale
    // snapshot until the panel remounted - refresh it at the moment the
    // user actually switches to look at it.
    setParamsText(JSON.stringify(values, null, 2));
    setParseError('');
    setMode('json');
  }

  function handleApply(): void {
    let parsed: unknown;
    try {
      parsed = JSON.parse(paramsText);
    } catch (err) {
      setParseError(err instanceof Error ? err.message : 'Invalid JSON');
      return;
    }
    if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
      setParseError('Params must be a JSON object.');
      return;
    }
    onValuesChange(parsed as Record<string, unknown>);
    setParseError('');
  }

  const hasInputs = catalogParams !== undefined && catalogParams.length > 0;
  // A catalog entry that resolved but declares zero constructor params (e.g.
  // z-score, which takes none) has nothing to edit - showing an always-empty
  // JSON textarea + Apply button there is just noise. `catalogParams` being
  // undefined (no catalog entry found at all) is a different case and still
  // falls through to the JSON editor below, since we genuinely don't know.
  const hasNoParams = catalogParams !== undefined && catalogParams.length === 0;

  const body = (
    <>
      {/* Per-param issues show under their input - in JSON mode there is none. */}
      <IssueList issues={hasInputs && mode === 'inputs' ? issues.general : [...issues.general, ...Object.values(issues.byParam).flat()]} />
      {extraFields}
      {facts}

      {hasNoParams ? (
        <p className="fragment-builder__message">No parameters.</p>
      ) : (
        <>
          {hasInputs && (
            <div className="params-editor__mode-toggle">
              <button
                type="button"
                className={mode === 'inputs' ? 'params-editor__mode-btn params-editor__mode-btn--active' : 'params-editor__mode-btn'}
                onClick={() => setMode('inputs')}
              >
                Inputs
              </button>
              <button
                type="button"
                className={mode === 'json' ? 'params-editor__mode-btn params-editor__mode-btn--active' : 'params-editor__mode-btn'}
                onClick={switchToJson}
              >
                JSON
              </button>
            </div>
          )}

          {hasInputs && mode === 'inputs' ? (
            <ParamsEditor
              params={catalogParams}
              values={values}
              choiceOverrides={choiceOverrides}
              contextVariables={contextVariables}
              trainerCatalog={trainerCatalog}
              callbacksAsList={callbacksAsList}
              weightOptions={weightOptions}
              gridSearch={gridSearch}
              gridRanges={gridRanges}
              issues={issues.byParam}
              onChange={onValuesChange}
            />
          ) : (
            <>
              <label>
                Params (JSON)
                <textarea rows={8} value={paramsText} onChange={(event) => setParamsText(event.target.value)} spellCheck={false} />
              </label>
              {parseError && <p className="fragment-builder__message--error">{parseError}</p>}
              <button type="button" onClick={handleApply}>
                Apply
              </button>
            </>
          )}
        </>
      )}
    </>
  );

  return (
    <div className="block-edit-panel">
      <div className="block-edit-panel__header">
        <strong>{title}</strong>
        <div className="block-edit-panel__header-actions">
          <button type="button" className="block-edit-panel__expand" onClick={() => setIsExpanded(true)} title="Expand">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2}>
              <path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7" />
            </svg>
          </button>
          <button type="button" onClick={onClose}>
            close
          </button>
        </div>
      </div>

      {!isExpanded && body}

      {isExpanded && (
        <div className="modal-overlay" onClick={() => setIsExpanded(false)}>
          <div className="modal-panel params-editor-modal" onClick={(event) => event.stopPropagation()}>
            <div className="modal-panel__header">
              <strong>{title}</strong>
              <button type="button" onClick={() => setIsExpanded(false)}>
                close
              </button>
            </div>
            {body}
          </div>
        </div>
      )}
    </div>
  );
}
