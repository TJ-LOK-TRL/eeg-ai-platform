import type { FragmentContext } from '../../shared/api/fragment';
import type { ConfigIssue } from '../../shared/api/runs';
import { OpenModelMenu } from '../../shared/components/OpenModelMenu';
import type { ConfigValidation } from '../runs/useConfigValidation';
import { ValidationStatus } from '../runs/ValidationStatus';
import type { BuilderTab } from './tabs';
import type { ExportState } from './useExperimentExport';
import type { TrainStatus } from './useExperimentTraining';

interface BuilderToolbarProps {
  activeTab: BuilderTab;
  saveError: string;
  trainStatus: TrainStatus;
  trainError: string;
  showYaml: boolean;
  onContextFieldChange: (field: keyof FragmentContext, value: string) => void;
  onShowTraceErrorDetails: () => void;
  // An experiment tab opened from a run: shows the YAML that run ran.
  onShowRunYaml: () => void;
  onSave: () => void;
  fetchModels: () => Promise<{ id: number; name: string }[]>;
  onOpenModel: (id: number) => void;
  onToggleYaml: () => void;
  // Model Editor: opens the model's options (on its Start node).
  onShowModelOptions: () => void;
  onTrainClick: () => void;
  // Export Python: the experiment as a zipped folder of plain Python.
  exportState: ExportState | null;
  onExportClick: () => void;
  // The engine's live check of an experiment tab's config.
  validation: ConfigValidation;
  onSelectIssue: (issue: ConfigIssue) => void;
}

const CONTEXT_FIELDS: (keyof FragmentContext)[] = ['n_channels', 'n_times', 'n_classes', 'sfreq'];

export function BuilderToolbar({
  activeTab,
  saveError,
  trainStatus,
  trainError,
  showYaml,
  onContextFieldChange,
  onShowTraceErrorDetails,
  onShowRunYaml,
  onSave,
  fetchModels,
  onOpenModel,
  onToggleYaml,
  onShowModelOptions,
  onTrainClick,
  exportState,
  onExportClick,
  validation,
  onSelectIssue,
}: BuilderToolbarProps): JSX.Element {
  // Errors block Train; the server would refuse the run anyway.
  const blockedByErrors = trainStatus !== 'running' && validation.status === 'invalid';
  const exportHere: ExportState | null = exportState?.tabId === activeTab.id ? exportState : null;
  return (
    <div className="fragment-builder__toolbar">
      {activeTab.kind === 'fragment' && (
        <div className="fragment-builder__context">
          {CONTEXT_FIELDS.map((field) => (
            <label key={field}>
              {field}
              <input type="number" value={activeTab.context[field]} onChange={(event) => onContextFieldChange(field, event.target.value)} />
            </label>
          ))}
        </div>
      )}

      <div className="fragment-builder__status">
        {activeTab.kind === 'fragment' && activeTab.traceStatus === 'computing' && <span>computing...</span>}
        {activeTab.kind === 'fragment' && activeTab.traceStatus === 'done' && <span className="fragment-builder__message">{activeTab.traceMessage}</span>}
        {activeTab.kind === 'fragment' && activeTab.traceStatus === 'error' && (
          <span className="fragment-builder__message--error">
            {activeTab.traceMessage}
            {activeTab.traceDetails && (
              <button type="button" className="fragment-builder__details-link" onClick={onShowTraceErrorDetails}>
                view details
              </button>
            )}
          </span>
        )}
        {activeTab.savedModelId !== null && <span className="fragment-builder__message">{activeTab.dirty ? 'saving...' : 'saved'}</span>}
        {saveError && <span className="fragment-builder__message--error">{saveError}</span>}
        {activeTab.kind === 'experiment' && activeTab.fromRun?.differs && (
          <span className="fragment-builder__message--error">
            Not exactly what run {activeTab.fromRun.runId} ran: a linked model has changed since.
            <button type="button" className="fragment-builder__details-link" onClick={onShowRunYaml}>
              view what it ran
            </button>
          </span>
        )}
        {activeTab.kind === 'experiment' && trainStatus === 'idle' && activeTab.compileError && (
          <span className="fragment-builder__message--error">{activeTab.compileError}</span>
        )}
        {activeTab.kind === 'experiment' && trainStatus === 'starting' && <span className="fragment-builder__message">starting...</span>}
        {activeTab.kind === 'experiment' && trainStatus === 'running' && <span className="fragment-builder__message">training...</span>}
        {activeTab.kind === 'experiment' && trainStatus === 'cancelled' && <span className="fragment-builder__message--error">cancelled</span>}
        {activeTab.kind === 'experiment' && trainStatus === 'error' && <span className="fragment-builder__message--error">{trainError}</span>}
        {activeTab.kind === 'experiment' && trainStatus === 'done' && <span className="fragment-builder__message">done</span>}
        {exportHere?.status === 'error' && (
          <span className="fragment-builder__message--error" title={exportHere.details}>
            Export failed: {exportHere.message}
          </span>
        )}
      </div>

      <div className="fragment-builder__toolbar-spacer" />

      {activeTab.kind === 'fragment' && (
        <button type="button" onClick={onShowModelOptions} title="Options for the whole model, e.g. a default weight initialisation">
          Model options
        </button>
      )}
      <button type="button" onClick={onSave}>
        Save
      </button>
      <OpenModelMenu fetchModels={fetchModels} onOpen={onOpenModel} />
      <button type="button" onClick={onToggleYaml}>
        {showYaml ? 'Hide YAML' : 'Show YAML'}
      </button>
      {activeTab.kind === 'experiment' && (
        <button
          type="button"
          disabled={exportState?.status === 'exporting' || validation.status === 'invalid'}
          title={
            validation.status === 'invalid'
              ? 'Fix the configuration errors first'
              : 'Download this experiment as plain Python that runs without the site (main.py, the engine code it uses, and how to run it)'
          }
          onClick={onExportClick}
        >
          {exportHere?.status === 'exporting' ? 'Exporting...' : 'Export Python'}
        </button>
      )}
      {activeTab.kind === 'experiment' && <ValidationStatus validation={validation} onSelectIssue={onSelectIssue} />}
      {activeTab.kind === 'experiment' && (
        <button
          type="button"
          className={trainStatus === 'running' ? 'btn-train btn-train--active' : 'btn-train'}
          disabled={trainStatus === 'starting' || blockedByErrors}
          title={blockedByErrors ? 'Fix the configuration errors first' : undefined}
          onClick={onTrainClick}
        >
          {trainStatus === 'starting' ? 'Starting...' : trainStatus === 'running' ? 'View progress' : 'Train'}
        </button>
      )}
    </div>
  );
}
