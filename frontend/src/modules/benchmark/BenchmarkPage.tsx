import { useEffect, useMemo, useRef, useState } from 'react';

import {
  listBenchmarkConfigs,
  getBenchmarkConfig,
  createBenchmarkConfig,
  updateBenchmarkConfig,
  type SaveBenchmarkRequest,
  type BenchmarkDetail,
} from '../../shared/api/benchmark';
import { apiErrorMessage } from '../../shared/api/client';
import { datasetParamChoices, type DatasetCatalogEntry } from '../../shared/api/dataset';
import type { EvaluatorCatalogEntry } from '../../shared/api/evaluation';
import { listExperimentModels, type ExperimentModelSummary } from '../../shared/api/experiment';
import type { PreprocessingCatalog } from '../../shared/api/preprocessing';
import { cancelRun, startRun, waitForRun, type ConfigIssue, type RunConfig } from '../../shared/api/runs';
import { Dropdown } from '../../shared/components/Dropdown';
import { OpenModelMenu } from '../../shared/components/OpenModelMenu';
import { ParamsEditor, type NestedCatalogEntry } from '../../shared/components/ParamsEditor';
import { ParsedTextInput } from '../../shared/components/ParsedTextInput';
import { ClassInstanceListEditor, type ClassInstanceEntry } from '../../shared/components/ClassInstanceListEditor';
import { IssueList } from '../../shared/components/IssueList';
import { YamlPanel } from '../../shared/components/YamlPanel';
import { useCurrentUser } from '../../shared/auth/authContext';
import { formatList, parseNumberList } from '../../shared/commaList';
import { hasErrors, issueTargets } from '../../shared/configIssues';
import { asClassSpec, classSpec } from '../../shared/specYaml';
import { useCatalog } from '../../shared/useCatalog';
import { useConfigValidation } from '../runs/useConfigValidation';
import { ValidationStatus } from '../runs/ValidationStatus';
import { BenchmarkHistoryPanel } from './BenchmarkHistoryPanel';
import { BenchmarkProgressPopup } from './BenchmarkProgressPopup';
import { locateBenchmarkIssue, type BenchmarkSection, type LocatedBenchmarkIssue } from './configIssues';
import { experimentSections } from './fromExperiment';
import { benchmarkStateToYamlConfig, benchmarkYamlText, yamlTextToBenchmarkState } from './yamlSync';
import { loadBenchmarkSession, saveBenchmarkSession } from './session';
import {
  makeBlankBenchmark,
  makeBenchmarkId,
  parallelToRecord,
  recordToParallel,
  uniqueName,
  type BenchmarkState,
  type BenchmarkDatasetEntry,
  type BenchmarkModelEntry,
  type Resource,
  type Spec,
} from './types';

function toSaveRequest(state: BenchmarkState): SaveBenchmarkRequest {
  return {
    name: state.name,
    datasets: state.datasets as unknown as Record<string, unknown>[],
    models: state.models as unknown as Record<string, unknown>[],
    evaluation: state.evaluation ?? {},
    seeds: state.seeds,
    output_dir: state.outputDir,
    skip_errors: state.skipErrors,
    verbose: state.verbose,
    parallel: parallelToRecord(state.parallel),
  };
}

function fromDetail(detail: BenchmarkDetail): BenchmarkState {
  return {
    id: detail.id,
    name: detail.name,
    evaluation: Object.keys(detail.evaluation).length > 0 ? detail.evaluation : null,
    datasets: detail.datasets as unknown as BenchmarkDatasetEntry[],
    models: detail.models as unknown as BenchmarkModelEntry[],
    seeds: detail.seeds,
    outputDir: detail.output_dir,
    skipErrors: detail.skip_errors,
    verbose: detail.verbose,
    parallel: recordToParallel(detail.parallel),
  };
}

export function BenchmarkPage(): JSX.Element {
  const user = useCurrentUser();
  const [restoredSession] = useState(() => loadBenchmarkSession(user.id));
  const [benchmark, setBenchmark] = useState<BenchmarkState>(() => restoredSession?.benchmark ?? makeBlankBenchmark());
  const datasetCatalog = useCatalog('datasets');
  const preprocessingCatalog = useCatalog('preprocessing');
  const evaluationCatalog = useCatalog('evaluation');
  const [experiments, setExperiments] = useState<ExperimentModelSummary[]>([]);
  const [takeError, setTakeError] = useState<string>('');
  const [saveState, setSaveState] = useState<'idle' | 'saving' | 'saved' | 'error'>('idle');
  const [saveError, setSaveError] = useState<string>('');
  const [showYaml, setShowYaml] = useState<boolean>(() => restoredSession?.showYaml ?? false);
  const [yamlDraft, setYamlDraft] = useState<string>('');
  const [yamlError, setYamlError] = useState<string>('');
  const [collapsedCards, setCollapsedCards] = useState<Set<string>>(() => restoredSession?.collapsedCardIds ?? new Set());
  const sessionPersistDebounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const yamlFocusedRef = useRef<boolean>(false);
  const yamlParseTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  // 'starting': the run is being created - nothing to follow yet, and Run must not start a second one.
  const [runStatus, setRunStatus] = useState<'idle' | 'starting' | 'running' | 'done' | 'error' | 'cancelled'>('idle');
  const [runError, setRunError] = useState<string>('');
  const [activeRunId, setActiveRunId] = useState<number | null>(null);
  const [showRunProgressPopup, setShowRunProgressPopup] = useState<boolean>(false);
  const [showHistory, setShowHistory] = useState<boolean>(false);
  const runAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    let cancelled = false;
    listExperimentModels()
      .then((found) => {
        if (!cancelled) setExperiments(found);
      })
      .catch((err: unknown) => {
        if (!cancelled) setTakeError(apiErrorMessage(err, 'Failed to list the saved experiments'));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const catalogError = [datasetCatalog, preprocessingCatalog, evaluationCatalog].map((catalog) => catalog.error).find(Boolean) ?? '';
  const splitCatalog: NestedCatalogEntry[] = [...(preprocessingCatalog.data?.preprocessors ?? []), ...(preprocessingCatalog.data?.augmentations ?? [])];

  // The engine's live check of the config being edited, each issue pinned to
  // its section and, where it has one, its dataset/model card.
  const yamlConfig = useMemo(() => benchmarkStateToYamlConfig(benchmark), [benchmark]);
  const validation = useConfigValidation('benchmark', yamlConfig);
  const locatedIssues = useMemo(() => validation.issues.map(locateBenchmarkIssue), [validation.issues]);
  const blockedByErrors = runStatus !== 'running' && validation.status === 'invalid';

  function sectionIssues(section: BenchmarkSection): LocatedBenchmarkIssue[] {
    return locatedIssues.filter((located) => located.section === section && located.index === null);
  }

  function entryIssues(section: BenchmarkSection, index: number): LocatedBenchmarkIssue[] {
    return locatedIssues.filter((located) => located.section === section && located.index === index);
  }

  function showIssue(issue: ConfigIssue): void {
    const { section, index } = locateBenchmarkIssue(issue);
    const entries = section === 'datasets' ? benchmark.datasets : section === 'models' ? benchmark.models : null;
    const entry = entries !== null && index !== null ? entries[index] : undefined;
    if (entry) {
      setCollapsedCards((prev) => {
        const next = new Set(prev);
        next.delete(entry.id);
        return next;
      });
    }
    const elementId = entry ? `benchmark-card-${entry.id}` : `benchmark-section-${section}`;
    // After the card has expanded.
    requestAnimationFrame(() => document.getElementById(elementId)?.scrollIntoView({ behavior: 'smooth', block: 'center' }));
  }

  // Keep the YAML mirror in sync with the page, unless the user is typing in it.
  useEffect(() => {
    if (yamlFocusedRef.current) return;
    setYamlDraft(benchmarkYamlText(benchmarkStateToYamlConfig(benchmark)));
  }, [benchmark]);

  // The draft (and which cards are collapsed, whether the YAML mirror is
  // open) survives a reload; Save is for configs kept under a name.
  useEffect(() => {
    if (sessionPersistDebounceRef.current) clearTimeout(sessionPersistDebounceRef.current);
    sessionPersistDebounceRef.current = setTimeout(() => saveBenchmarkSession(user.id, benchmark, collapsedCards, showYaml), 500);
    return () => {
      if (sessionPersistDebounceRef.current) clearTimeout(sessionPersistDebounceRef.current);
    };
  }, [user.id, benchmark, collapsedCards, showYaml]);

  function tryApplyYaml(text: string): void {
    try {
      setBenchmark((prev) => yamlTextToBenchmarkState(text, prev));
      setSaveState('idle');
      setYamlError('');
    } catch (err) {
      setYamlError(err instanceof Error ? err.message : 'Invalid YAML');
    }
  }

  function handleYamlChange(text: string): void {
    setYamlDraft(text);
    if (yamlParseTimerRef.current) clearTimeout(yamlParseTimerRef.current);
    yamlParseTimerRef.current = setTimeout(() => tryApplyYaml(text), 500);
  }

  function handleYamlBlur(): void {
    yamlFocusedRef.current = false;
    if (yamlParseTimerRef.current) {
      clearTimeout(yamlParseTimerRef.current);
      yamlParseTimerRef.current = null;
      tryApplyYaml(yamlDraft);
    }
  }

  function toggleCollapsed(id: string): void {
    setCollapsedCards((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  function patch(next: Partial<BenchmarkState>): void {
    setBenchmark((prev) => ({ ...prev, ...next }));
    setSaveState('idle');
  }

  function updateDataset(id: string, next: Partial<BenchmarkDatasetEntry>): void {
    setBenchmark((prev) => {
      const renamed = prev.datasets.find((entry) => entry.id === id);
      const datasets = prev.datasets.map((entry) => (entry.id === id ? { ...entry, ...next } : entry));
      // A model's dataset restriction follows the dataset's new name.
      const models =
        renamed && next.name !== undefined && next.name !== renamed.name
          ? prev.models.map((model) => ({ ...model, datasets: model.datasets?.map((name) => (name === renamed.name ? next.name! : name)) ?? null }))
          : prev.models;
      return { ...prev, datasets, models };
    });
    setSaveState('idle');
  }

  function removeDataset(id: string): void {
    setBenchmark((prev) => {
      const removed = prev.datasets.find((entry) => entry.id === id);
      return {
        ...prev,
        datasets: prev.datasets.filter((entry) => entry.id !== id),
        models: prev.models.map((model) => ({ ...model, datasets: model.datasets?.filter((name) => name !== removed?.name) ?? null })),
      };
    });
    setSaveState('idle');
  }

  function updateModel(id: string, next: Partial<BenchmarkModelEntry>): void {
    patch({ models: benchmark.models.map((entry) => (entry.id === id ? { ...entry, ...next } : entry)) });
  }

  function removeModel(id: string): void {
    patch({ models: benchmark.models.filter((entry) => entry.id !== id) });
  }

  // Compiles the experiment as the Experiment page does and hands its sections to `apply`.
  async function takeFrom(experimentId: number, apply: (sections: Awaited<ReturnType<typeof experimentSections>>) => void): Promise<void> {
    setTakeError('');
    try {
      apply(await experimentSections(experimentId));
    } catch (err) {
      setTakeError(apiErrorMessage(err, 'Failed to take the experiment'));
    }
  }

  function addDatasetFrom(experimentId: number): void {
    void takeFrom(experimentId, ({ source, dataset, datasetName }) =>
      setBenchmark((prev) => ({
        ...prev,
        datasets: [...prev.datasets, { id: makeBenchmarkId('ds'), name: uniqueName(datasetName, prev.datasets), ...dataset, source }],
      })),
    );
  }

  function addModelFrom(experimentId: number): void {
    void takeFrom(experimentId, ({ source, model }) =>
      setBenchmark((prev) => ({
        ...prev,
        models: [
          ...prev.models,
          { id: makeBenchmarkId('model'), name: uniqueName(source.experimentName, prev.models), ...model, split: [], datasets: null, source },
        ],
      })),
    );
  }

  function retakeDataset(entry: BenchmarkDatasetEntry): void {
    if (entry.source) void takeFrom(entry.source.experimentId, ({ source, dataset }) => updateDataset(entry.id, { ...dataset, source }));
  }

  function retakeModel(entry: BenchmarkModelEntry): void {
    if (entry.source) void takeFrom(entry.source.experimentId, ({ source, model }) => updateModel(entry.id, { model: model.model, source }));
  }

  async function handleSave(): Promise<void> {
    setSaveState('saving');
    setSaveError('');
    try {
      const request = toSaveRequest(benchmark);
      const summary = benchmark.id === null ? await createBenchmarkConfig(request) : await updateBenchmarkConfig(benchmark.id, request);
      setBenchmark((prev) => ({ ...prev, id: summary.id }));
      setSaveState('saved');
    } catch (err) {
      setSaveState('error');
      setSaveError(err instanceof Error ? err.message : 'Failed to save benchmark');
    }
  }

  async function handleOpen(id: number): Promise<void> {
    const detail = await getBenchmarkConfig(id);
    setBenchmark(fromDetail(detail));
    setSaveState('idle');
  }

  // What a run ran, from History, as a new unsaved benchmark: saving it creates
  // a new one; the benchmark the run came from is untouched.
  function handleOpenRunVersion(run: RunConfig): void {
    try {
      const state = yamlTextToBenchmarkState(benchmarkYamlText(run.yaml_config), makeBlankBenchmark());
      setBenchmark({ ...state, id: null, name: `${run.name} (run ${run.id})` });
      setSaveState('idle');
      setSaveError('');
    } catch (err) {
      setSaveState('error');
      setSaveError(err instanceof Error ? `Can't open what run ${run.id} ran: ${err.message}` : `Failed to open run ${run.id}`);
    }
  }

  async function handleRun(): Promise<void> {
    runAbortRef.current?.abort();
    setRunStatus('starting');
    setRunError('');
    setActiveRunId(null);

    const controller = new AbortController();
    runAbortRef.current = controller;
    try {
      const { run_id } = await startRun({ kind: 'benchmark', name: benchmark.name, yaml_config: yamlConfig, benchmark_id: benchmark.id });
      setActiveRunId(run_id);
      setRunStatus('running');
      setShowRunProgressPopup(true);
      const run = await waitForRun(run_id, { signal: controller.signal });
      if (controller.signal.aborted) return;
      if (run.status === 'done') {
        setRunStatus('done');
      } else if (run.status === 'cancelled') {
        setRunStatus('cancelled');
      } else {
        setRunStatus('error');
        setRunError(run.error_message ?? `Benchmark run ${run.status}`);
      }
    } catch (err) {
      if (controller.signal.aborted) return;
      setRunStatus('error');
      setRunError(apiErrorMessage(err, 'Benchmark run failed'));
    }
  }

  async function handleCancelRun(): Promise<void> {
    if (activeRunId === null) return;
    runAbortRef.current?.abort();
    setRunStatus('cancelled');
    try {
      await cancelRun(activeRunId);
    } catch {
      // The popup's own WebSocket already shows the outcome, whatever this
      // request's - same as Experiment's Cancel.
    }
  }

  function handleRunButtonClick(): void {
    if (runStatus === 'starting') return;
    if (runStatus === 'running') {
      setShowRunProgressPopup(true);
      return;
    }
    void handleRun();
  }

  const experimentOptions = experiments.map((experiment) => ({ value: String(experiment.id), label: experiment.name }));

  return (
    <div className="page benchmark-page">
      <h1>Benchmarks</h1>

      <div className="fragment-builder__toolbar">
        <input
          type="text"
          className="benchmark-page__name-input"
          value={benchmark.name}
          onChange={(event) => patch({ name: event.target.value })}
        />
        <div className="fragment-builder__status">
          {saveState === 'saving' && <span className="fragment-builder__message">saving...</span>}
          {saveState === 'saved' && <span className="fragment-builder__message">saved</span>}
          {saveState === 'error' && <span className="fragment-builder__message--error">{saveError}</span>}
          {catalogError && <span className="fragment-builder__message--error">{catalogError}</span>}
          {takeError && <span className="fragment-builder__message--error">{takeError}</span>}
          {runStatus === 'starting' && <span className="fragment-builder__message">starting...</span>}
          {runStatus === 'running' && <span className="fragment-builder__message">running...</span>}
          {runStatus === 'error' && <span className="fragment-builder__message--error">{runError}</span>}
          {runStatus === 'done' && <span className="fragment-builder__message">done</span>}
          {runStatus === 'cancelled' && <span className="fragment-builder__message--error">cancelled</span>}
        </div>
        <div className="fragment-builder__toolbar-spacer" />
        <button type="button" onClick={() => void handleSave()}>
          Save
        </button>
        <OpenModelMenu fetchModels={listBenchmarkConfigs} onOpen={(id) => void handleOpen(id)} />
        <button type="button" onClick={() => setBenchmark(makeBlankBenchmark())}>
          New
        </button>
        <button type="button" onClick={() => setShowYaml((v) => !v)}>
          {showYaml ? 'Hide YAML' : 'Show YAML'}
        </button>
        <ValidationStatus validation={validation} onSelectIssue={showIssue} />
        <button
          type="button"
          className={runStatus === 'running' ? 'btn-train btn-train--active' : 'btn-train'}
          disabled={runStatus === 'starting' || blockedByErrors}
          title={blockedByErrors ? 'Fix the configuration errors first' : undefined}
          onClick={handleRunButtonClick}
        >
          {runStatus === 'starting' ? 'Starting...' : runStatus === 'running' ? 'View progress' : 'Run'}
        </button>
        <button type="button" className="tab-bar__history-btn" onClick={() => setShowHistory(true)} title="Benchmark history">
          History
        </button>
      </div>

      {showRunProgressPopup && activeRunId !== null && (
        <BenchmarkProgressPopup
          runId={activeRunId}
          onClose={() => setShowRunProgressPopup(false)}
          onCancel={() => void handleCancelRun()}
        />
      )}

      {showHistory && (
        <BenchmarkHistoryPanel
          onOpenBenchmark={(benchmarkConfigId) => {
            setShowHistory(false);
            void handleOpen(benchmarkConfigId);
          }}
          onOpenRunConfig={(run) => {
            setShowHistory(false);
            handleOpenRunVersion(run);
          }}
          onClose={() => setShowHistory(false)}
        />
      )}

      <div className="benchmark-page__layout">
        <div className="benchmark-page__main">
          <p className="fragment-builder__message--muted">
            Every dataset against every model, under one evaluation. Datasets and models are taken from saved experiments, compiled as the
            Experiment page compiles them; the YAML panel edits any part of them.
          </p>

          <div className="benchmark-section" id="benchmark-section-settings">
            <div className="benchmark-section__header">
              <h2>Settings</h2>
            </div>
            <IssueList issues={sectionIssues('settings').map(({ issue }) => issue)} />
            <div className="benchmark-settings-row">
              <label>
                Seeds
                <ParsedTextInput<number[]> value={benchmark.seeds} format={formatList} parse={parseNumberList} onChange={(seeds) => patch({ seeds })} />
              </label>
              <label>
                Output dir
                <input type="text" className="param-row__input" value={benchmark.outputDir} onChange={(event) => patch({ outputDir: event.target.value })} />
              </label>
              <label>
                Verbose
                <input type="number" className="param-row__input" value={benchmark.verbose} onChange={(event) => patch({ verbose: Number(event.target.value) })} />
              </label>
              <label>
                Skip errors
                <Toggle on={benchmark.skipErrors} onChange={(skipErrors) => patch({ skipErrors })} />
              </label>
            </div>
          </div>

          <div className="benchmark-section">
            <div className="benchmark-section__header">
              <h2>Parallel execution</h2>
            </div>
            <div className="benchmark-settings-row">
              <label>
                Enabled
                <Toggle on={benchmark.parallel.enabled} onChange={(enabled) => patch({ parallel: { ...benchmark.parallel, enabled } })} />
              </label>
              {benchmark.parallel.enabled && (
                <>
                  <label>
                    GPU ids
                    <ParsedTextInput<number[]>
                      value={benchmark.parallel.gpuIds}
                      format={formatList}
                      parse={parseNumberList}
                      onChange={(gpuIds) => patch({ parallel: { ...benchmark.parallel, gpuIds } })}
                      placeholder="auto-detect"
                    />
                  </label>
                  <label>
                    CPU workers
                    <input
                      type="number"
                      min={1}
                      className="param-row__input"
                      value={benchmark.parallel.cpuWorkers}
                      onChange={(event) => patch({ parallel: { ...benchmark.parallel, cpuWorkers: Number(event.target.value) } })}
                    />
                  </label>
                </>
              )}
            </div>
            <p className="fragment-builder__message--muted">
              One model runs per GPU at a time; the CPU pool runs this many at a time. Each model's resource says which pool it runs in.
            </p>
          </div>

          <div className="benchmark-section" id="benchmark-section-evaluation">
            <div className="benchmark-section__header">
              <h2>Evaluation</h2>
            </div>
            <EvaluationPanel
              value={benchmark.evaluation}
              catalog={evaluationCatalog.data?.evaluators ?? []}
              issues={sectionIssues('evaluation')}
              onChange={(evaluation) => patch({ evaluation })}
            />
          </div>

          <div className="benchmark-section" id="benchmark-section-datasets">
            <div className="benchmark-section__header">
              <h2>Datasets</h2>
              <Dropdown
                value=""
                options={[{ value: '', label: '+ From experiment...' }, ...experimentOptions]}
                onChange={(next) => {
                  if (next) addDatasetFrom(Number(next));
                }}
              />
            </div>
            <IssueList issues={sectionIssues('datasets').map(({ issue }) => issue)} />
            {benchmark.datasets.length === 0 && (
              <p className="fragment-builder__message--muted">No datasets yet: take one from an experiment (its dataset, epoching and pipeline).</p>
            )}
            {benchmark.datasets.map((entry, index) => (
              <DatasetEntryCard
                key={entry.id}
                entry={entry}
                issues={entryIssues('datasets', index)}
                datasetCatalog={datasetCatalog.data ?? []}
                preprocessingCatalog={preprocessingCatalog.data}
                collapsed={collapsedCards.has(entry.id)}
                onToggleCollapsed={() => toggleCollapsed(entry.id)}
                onChange={(next) => updateDataset(entry.id, next)}
                onRetake={() => retakeDataset(entry)}
                onRemove={() => removeDataset(entry.id)}
              />
            ))}
          </div>

          <div className="benchmark-section" id="benchmark-section-models">
            <div className="benchmark-section__header">
              <h2>Models</h2>
              <Dropdown
                value=""
                options={[{ value: '', label: '+ From experiment...' }, ...experimentOptions]}
                onChange={(next) => {
                  if (next) addModelFrom(Number(next));
                }}
              />
            </div>
            <IssueList issues={sectionIssues('models').map(({ issue }) => issue)} />
            {benchmark.models.length === 0 && (
              <p className="fragment-builder__message--muted">No models yet: take one from an experiment (its network and trainer, or its classical pipeline).</p>
            )}
            {benchmark.models.map((entry, index) => (
              <ModelEntryCard
                key={entry.id}
                entry={entry}
                issues={entryIssues('models', index)}
                datasetNames={benchmark.datasets.map((dataset) => dataset.name)}
                splitCatalog={splitCatalog}
                collapsed={collapsedCards.has(entry.id)}
                onToggleCollapsed={() => toggleCollapsed(entry.id)}
                onChange={(next) => updateModel(entry.id, next)}
                onRetake={() => retakeModel(entry)}
                onRemove={() => removeModel(entry.id)}
              />
            ))}
          </div>
        </div>

        {showYaml && (
          <div className="benchmark-page__yaml-col">
            <YamlPanel
              value={yamlDraft}
              error={yamlError}
              onChange={handleYamlChange}
              onFocus={() => {
                yamlFocusedRef.current = true;
              }}
              onBlur={handleYamlBlur}
              handlePosition="bottom"
              storageId="benchmark"
            />
          </div>
        )}
      </div>
    </div>
  );
}

function Toggle({ on, onChange }: { on: boolean; onChange: (next: boolean) => void }): JSX.Element {
  return (
    <button type="button" className={on ? 'param-toggle param-toggle--on' : 'param-toggle'} onClick={() => onChange(!on)} aria-pressed={on}>
      <span className="param-toggle__thumb" />
    </button>
  );
}

function EvaluationPanel({
  value,
  catalog,
  issues,
  onChange,
}: {
  value: Spec | null;
  catalog: EvaluatorCatalogEntry[];
  issues: LocatedBenchmarkIssue[];
  onChange: (next: Spec | null) => void;
}): JSX.Element {
  const [className, params] = (value && asClassSpec(value)) ?? ['', {}];
  const entry = catalog.find((candidate) => candidate.type === className) ?? null;
  const targets = issueTargets(issues);

  return (
    <>
      <IssueList issues={targets.general} />
      <div className="benchmark-entry-card__subsection">
        <span>Evaluator</span>
        <Dropdown
          value={className}
          options={[{ value: '', label: 'Select...' }, ...catalog.map((candidate) => ({ value: candidate.type, label: candidate.label }))]}
          onChange={(next) => onChange(next ? classSpec(next, {}) : null)}
        />
        {entry && entry.params.length > 0 && (
          <ParamsEditor params={entry.params} values={params} onChange={(next) => onChange(classSpec(className, next))} issues={targets.byParam} />
        )}
      </div>
    </>
  );
}

function entryCardClass(issues: LocatedBenchmarkIssue[]): string {
  if (issues.length === 0) return 'benchmark-entry-card';
  return `benchmark-entry-card benchmark-entry-card--${hasErrors(issues.map(({ issue }) => issue)) ? 'error' : 'warning'}`;
}

function EntryHeader({
  name,
  source,
  collapsed,
  what,
  onToggleCollapsed,
  onRename,
  onRetake,
  onRemove,
}: {
  name: string;
  source: BenchmarkDatasetEntry['source'];
  collapsed: boolean;
  what: string;
  onToggleCollapsed: () => void;
  onRename: (name: string) => void;
  onRetake: () => void;
  onRemove: () => void;
}): JSX.Element {
  return (
    <div className="benchmark-entry-card__header">
      <button type="button" className="benchmark-entry-card__collapse" onClick={onToggleCollapsed} title={collapsed ? 'Expand' : 'Collapse'}>
        {collapsed ? '▸' : '▾'}
      </button>
      <input type="text" className="param-row__input benchmark-entry-card__title" value={name} onChange={(event) => onRename(event.target.value)} />
      {source && (
        <>
          <span className="benchmark-model-badge benchmark-model-badge--builder" title={`Taken from the experiment "${source.experimentName}"`}>
            {source.experimentName}
          </span>
          <button type="button" className="callback-list-editor__remove" onClick={onRetake} title={`Take the ${what} again from "${source.experimentName}" as it is now`}>
            update
          </button>
        </>
      )}
      <button type="button" className="callback-list-editor__remove" onClick={onRemove} title={`Remove ${what}`}>
        remove
      </button>
    </div>
  );
}

// "A -> B -> C", or "none".
function stepNames(steps: unknown): string {
  const names = Array.isArray(steps) ? steps.map((step) => asClassSpec(step)?.[0] ?? '?') : [];
  return names.length > 0 ? names.join(' → ') : 'none';
}

function DatasetEntryCard({
  entry,
  issues,
  datasetCatalog,
  preprocessingCatalog,
  collapsed,
  onToggleCollapsed,
  onChange,
  onRetake,
  onRemove,
}: {
  entry: BenchmarkDatasetEntry;
  issues: LocatedBenchmarkIssue[];
  datasetCatalog: DatasetCatalogEntry[];
  preprocessingCatalog: PreprocessingCatalog | null;
  collapsed: boolean;
  onToggleCollapsed: () => void;
  onChange: (next: Partial<BenchmarkDatasetEntry>) => void;
  onRetake: () => void;
  onRemove: () => void;
}): JSX.Element {
  const [datasetClass, datasetParams] = asClassSpec(entry.dataset) ?? ['', {}];
  const catalogEntry = datasetCatalog.find((candidate) => candidate.name === datasetClass) ?? null;
  const trials = (entry.preprocessing.trials ?? {}) as Record<string, unknown>;
  const [epochingClass, epochingParams] = asClassSpec(trials.epoching) ?? ['', {}];
  const epochingEntry = preprocessingCatalog?.epochings.find((candidate) => candidate.type === epochingClass) ?? null;
  // Param issues show under their field; the rest at the top, even collapsed.
  const targets = issueTargets(issues);

  function setEpoching(params: Record<string, unknown>): void {
    onChange({ preprocessing: { ...entry.preprocessing, trials: { ...trials, epoching: classSpec(epochingClass, params) } } });
  }

  return (
    <div className={entryCardClass(issues)} id={`benchmark-card-${entry.id}`}>
      <EntryHeader
        name={entry.name}
        source={entry.source}
        collapsed={collapsed}
        what="dataset"
        onToggleCollapsed={onToggleCollapsed}
        onRename={(name) => onChange({ name })}
        onRetake={onRetake}
        onRemove={onRemove}
      />
      <IssueList issues={collapsed ? issues.map(({ issue }) => issue) : targets.general} />
      {!collapsed && (
        <>
          <div className="benchmark-entry-card__subsection">
            <span>{datasetClass || 'Dataset'}</span>
            {catalogEntry ? (
              <ParamsEditor
                params={catalogEntry.params}
                values={datasetParams}
                onChange={(next) => onChange({ dataset: classSpec(datasetClass, next) })}
                choiceOverrides={datasetParamChoices(catalogEntry)}
                issues={targets.byParam}
              />
            ) : (
              <p className="fragment-builder__message--muted">Not in the dataset catalog.</p>
            )}
          </div>
          <div className="benchmark-entry-card__subsection">
            <span>Epoching: {epochingClass || 'none'}</span>
            {epochingEntry && epochingEntry.params.length > 0 && (
              <ParamsEditor params={epochingEntry.params} values={epochingParams} onChange={setEpoching} />
            )}
          </div>
          <div className="benchmark-entry-card__subsection">
            <span>Preprocessing</span>
            <p className="fragment-builder__message--muted">
              Recordings: {stepNames(trials.on_recordings)}. Trials: {stepNames(trials.on_trials)}. Split: {stepNames(entry.preprocessing.split)}.
            </p>
          </div>
        </>
      )}
    </div>
  );
}

// What a model spec is, in a line: its class and, for the usual wrappers, what they wrap.
function modelSummary(model: Spec): string {
  const [wrapper, params] = asClassSpec(model) ?? ['?', {}];
  if (wrapper === 'NNWrapper') {
    const network = asClassSpec(params.nn_model)?.[0] ?? '?';
    const procedure = asClassSpec(params.training)?.[0] ?? 'SingleRun';
    const testTime = Array.isArray(params.test_time) && params.test_time.length > 0 ? `, test time: ${stepNames(params.test_time)}` : '';
    return `${network}, trained by ${procedure}${testTime}`;
  }
  if (wrapper === 'EncoderClassifierWrapper') {
    const encoder = asClassSpec(params.encoder)?.[0] ?? '?';
    const [classifier, classifierParams] = asClassSpec(params.classifier) ?? ['?', {}];
    if (classifier === 'PipelineClassifier') {
      const steps = Array.isArray(classifierParams.steps) && classifierParams.steps.length > 0 ? `${stepNames(classifierParams.steps)} → ` : '';
      return `${encoder} → ${steps}${asClassSpec(classifierParams.classifier)?.[0] ?? '?'}`;
    }
    return `${encoder} → ${classifier}`;
  }
  return wrapper;
}

function ModelEntryCard({
  entry,
  issues,
  datasetNames,
  splitCatalog,
  collapsed,
  onToggleCollapsed,
  onChange,
  onRetake,
  onRemove,
}: {
  entry: BenchmarkModelEntry;
  issues: LocatedBenchmarkIssue[];
  datasetNames: string[];
  splitCatalog: NestedCatalogEntry[];
  collapsed: boolean;
  onToggleCollapsed: () => void;
  onChange: (next: Partial<BenchmarkModelEntry>) => void;
  onRetake: () => void;
  onRemove: () => void;
}): JSX.Element {
  // The list editor keys its rows by id; a split is a plain list of {Class: params}.
  const splitRows: ClassInstanceEntry[] = entry.split.map((step, index) => {
    const [className, params] = asClassSpec(step) ?? ['', {}];
    return { id: `${entry.id}-split-${index}`, className, params };
  });

  function toggleDataset(name: string): void {
    const current = entry.datasets ?? datasetNames;
    const next = current.includes(name) ? current.filter((candidate) => candidate !== name) : [...current, name];
    onChange({ datasets: datasetNames.every((candidate) => next.includes(candidate)) ? null : next });
  }

  return (
    <div className={entryCardClass(issues)} id={`benchmark-card-${entry.id}`}>
      <EntryHeader
        name={entry.name}
        source={entry.source}
        collapsed={collapsed}
        what="model"
        onToggleCollapsed={onToggleCollapsed}
        onRename={(name) => onChange({ name })}
        onRetake={onRetake}
        onRemove={onRemove}
      />
      <IssueList issues={issues.map(({ issue }) => issue)} />
      {!collapsed && (
        <>
          <p className="fragment-builder__message--muted">{modelSummary(entry.model)}</p>
          <div className="benchmark-settings-row">
            <label>
              Resource
              <Dropdown<Resource>
                value={entry.resource}
                options={[
                  { value: 'gpu', label: 'GPU pool' },
                  { value: 'cpu', label: 'CPU pool' },
                ]}
                onChange={(resource) => onChange({ resource })}
              />
            </label>
          </div>
          <div className="benchmark-entry-card__subsection">
            <span>Datasets</span>
            <div className="benchmark-settings-row">
              {datasetNames.map((name) => (
                <label key={name}>
                  <input type="checkbox" checked={entry.datasets === null || entry.datasets.includes(name)} onChange={() => toggleDataset(name)} />
                  {name}
                </label>
              ))}
            </div>
          </div>
          <div className="benchmark-entry-card__subsection">
            <span>Split steps of this model</span>
            <ClassInstanceListEditor
              catalog={splitCatalog}
              value={splitRows}
              onChange={(next) => onChange({ split: next.map((row) => classSpec(row.className, row.params)) })}
              emptyMessage="None: the model takes each dataset's trials as its split leaves them."
            />
          </div>
        </>
      )}
    </div>
  );
}
