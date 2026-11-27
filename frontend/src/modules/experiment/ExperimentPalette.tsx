import { useMemo, useState } from 'react';

import type { ClassicalCatalog } from '../../shared/api/classical';
import { paradigmLabel, type DatasetCatalogEntry } from '../../shared/api/dataset';
import type { EvaluatorCatalogEntry } from '../../shared/api/evaluation';
import type { ModelSummary } from '../../shared/api/fragment';
import type { PreprocessingCatalogEntry, PreprocessingModelSummary } from '../../shared/api/preprocessing';
import { PaletteItem, PaletteNote, PaletteSection, PaletteShell, type PaletteItemVariant } from '../../shared/components/Palette';
import type { NestedCatalogEntry } from '../../shared/components/ParamsEditor';
import { CLASSICAL_KINDS, type ClassicalKind } from './types';

export const EXPERIMENT_DRAG_MIME = 'application/experiment-block';

export type ExperimentDragPayload =
  | { kind: 'modelRef'; savedModelId: number; name: string }
  | { kind: 'preprocessingRef'; savedModelId: number; name: string }
  | ({ kind: 'dataset' } & DatasetCatalogEntry)
  | ({ kind: 'epoching' } & PreprocessingCatalogEntry)
  | ({ kind: 'evaluator' } & EvaluatorCatalogEntry)
  | { kind: 'trainer' }
  // hparams: an encoder's HParams class (see EncoderCatalogEntry).
  | { kind: ClassicalKind; type: string; label: string; hparams?: string | null };

interface ExperimentPaletteProps {
  completeModels: ModelSummary[];
  modelsLoading: boolean;
  modelsError: string;
  onNewModel: () => void;
  datasets: DatasetCatalogEntry[];
  datasetsLoading: boolean;
  datasetsError: string;
  completePreprocessing: PreprocessingModelSummary[];
  preprocessingLoading: boolean;
  preprocessingError: string;
  onNewPreprocessing: () => void;
  // How the experiment cuts its dataset's recordings into trials (EventEpoching, ...).
  epochings: PreprocessingCatalogEntry[];
  evaluators: EvaluatorCatalogEntry[];
  evaluatorsLoading: boolean;
  evaluatorsError: string;
  classicalCatalog: ClassicalCatalog | null;
  classicalLoading: boolean;
  classicalError: string;
}

const CLASSICAL_TITLES: Record<ClassicalKind, string> = { encoder: 'Encoders', step: 'Steps', classifier: 'Classifiers' };

export function ExperimentPalette({
  completeModels,
  modelsLoading,
  modelsError,
  onNewModel,
  datasets,
  datasetsLoading,
  datasetsError,
  completePreprocessing,
  preprocessingLoading,
  preprocessingError,
  onNewPreprocessing,
  epochings,
  evaluators,
  evaluatorsLoading,
  evaluatorsError,
  classicalCatalog,
  classicalLoading,
  classicalError,
}: ExperimentPaletteProps): JSX.Element {
  const [query, setQuery] = useState<string>('');
  const normalized = query.trim().toLowerCase();
  const searching = normalized !== '';

  const modelEntries = useMemo(
    () => (normalized ? completeModels.filter((model) => model.name.toLowerCase().includes(normalized)) : completeModels),
    [completeModels, normalized],
  );
  const datasetEntries = useMemo(
    () => (normalized ? datasets.filter((entry) => entry.name.toLowerCase().includes(normalized)) : datasets),
    [datasets, normalized],
  );
  const preprocessingEntries = useMemo(
    () => (normalized ? completePreprocessing.filter((model) => model.name.toLowerCase().includes(normalized)) : completePreprocessing),
    [completePreprocessing, normalized],
  );
  const classicalEntries = useMemo(() => {
    const byKind: Record<ClassicalKind, (NestedCatalogEntry & { hparams?: string | null })[]> = {
      encoder: classicalCatalog?.encoders ?? [],
      step: classicalCatalog?.steps ?? [],
      classifier: classicalCatalog?.classifiers ?? [],
    };
    return CLASSICAL_KINDS.map((kind) => ({
      kind,
      entries: normalized ? byKind[kind].filter((entry) => entry.label.toLowerCase().includes(normalized)) : byKind[kind],
    }));
  }, [classicalCatalog, normalized]);
  const epochingEntries = useMemo(
    () => (normalized ? epochings.filter((entry) => entry.label.toLowerCase().includes(normalized)) : epochings),
    [epochings, normalized],
  );
  const evaluatorEntries = useMemo(
    () => (normalized ? evaluators.filter((entry) => entry.label.toLowerCase().includes(normalized)) : evaluators),
    [evaluators, normalized],
  );

  return (
    <PaletteShell title="Palette" query={query} onQueryChange={setQuery} searchPlaceholder="Search...">
      <PaletteSection
        id="experiment.models"
        title="Models"
        count={modelEntries.length}
        forceOpen={searching}
        action={{ label: '+ New', title: 'Build a new model in a Model Editor tab', onClick: onNewModel }}
      >
        {modelsLoading && <PaletteNote>Loading...</PaletteNote>}
        {modelsError && <PaletteNote tone="error">{modelsError}</PaletteNote>}
        {!modelsLoading && !modelsError && modelEntries.length === 0 && <PaletteNote>Complete a model in a Model Editor tab first.</PaletteNote>}
        {modelEntries.map((model) => (
          <ExperimentPaletteItem
            key={model.id}
            payload={{ kind: 'modelRef', savedModelId: model.id, name: model.name }}
            variant="reference"
            title={`Insert a live reference to "${model.name}" - double-click on the canvas to edit it in Model Editor`}
          >
            {model.name}
          </ExperimentPaletteItem>
        ))}
      </PaletteSection>

      <PaletteSection id="experiment.datasets" title="Datasets" count={datasetEntries.length} forceOpen={searching}>
        {datasetsLoading && <PaletteNote>Loading datasets...</PaletteNote>}
        {datasetsError && <PaletteNote tone="error">{datasetsError}</PaletteNote>}
        {datasetEntries.map((entry) => (
          <ExperimentPaletteItem
            key={entry.name}
            payload={{ kind: 'dataset', ...entry }}
            variant="dataset"
            title={[paradigmLabel(entry.paradigm), entry.subjects ? `${entry.subjects.length} subjects` : null, `${entry.classes.length} classes`]
              .filter(Boolean)
              .join(' · ')}
          >
            {entry.name}
          </ExperimentPaletteItem>
        ))}
      </PaletteSection>

      <PaletteSection
        id="experiment.preprocessing"
        title="Preprocessing"
        count={preprocessingEntries.length}
        forceOpen={searching}
        action={{ label: '+ New', title: 'Build a new pipeline in a Preprocessing tab', onClick: onNewPreprocessing }}
      >
        {preprocessingLoading && <PaletteNote>Loading...</PaletteNote>}
        {preprocessingError && <PaletteNote tone="error">{preprocessingError}</PaletteNote>}
        {!preprocessingLoading && !preprocessingError && preprocessingEntries.length === 0 && (
          <PaletteNote>Complete a pipeline in a Preprocessing tab first.</PaletteNote>
        )}
        {preprocessingEntries.map((model) => (
          <ExperimentPaletteItem
            key={model.id}
            payload={{ kind: 'preprocessingRef', savedModelId: model.id, name: model.name }}
            variant="reference"
            title={`Insert a live reference to "${model.name}" - double-click on the canvas to edit it in Preprocessing`}
          >
            {model.name}
          </ExperimentPaletteItem>
        ))}
      </PaletteSection>

      <PaletteSection id="experiment.epochings" title="Epoching" count={epochingEntries.length} forceOpen={searching}>
        {preprocessingLoading && <PaletteNote>Loading...</PaletteNote>}
        {epochingEntries.map((entry) => (
          <ExperimentPaletteItem
            key={entry.type}
            payload={{ kind: 'epoching', ...entry }}
            variant="dataset"
            title={`Cuts the recordings into trials: ${entry.params.map((param) => param.name).join(', ')}`}
          >
            {entry.label}
          </ExperimentPaletteItem>
        ))}
      </PaletteSection>

      <PaletteSection id="experiment.evaluators" title="Evaluation" count={evaluatorEntries.length} forceOpen={searching}>
        {evaluatorsLoading && <PaletteNote>Loading...</PaletteNote>}
        {evaluatorsError && <PaletteNote tone="error">{evaluatorsError}</PaletteNote>}
        {evaluatorEntries.map((entry) => (
          <ExperimentPaletteItem
            key={entry.type}
            payload={{ kind: 'evaluator', ...entry }}
            variant="evaluator"
            title={entry.params.map((param) => param.name).join(', ')}
          >
            {entry.label}
          </ExperimentPaletteItem>
        ))}
      </PaletteSection>

      {/* A classical model instead of a network: Encoder -> Steps (scaling, selectors, ...) -> Classifier. */}
      {classicalEntries.map(({ kind, entries }) => (
        <PaletteSection key={kind} id={`experiment.${kind}s`} title={CLASSICAL_TITLES[kind]} count={entries.length} forceOpen={searching}>
          {classicalLoading && <PaletteNote>Loading...</PaletteNote>}
          {classicalError && <PaletteNote tone="error">{classicalError}</PaletteNote>}
          {entries.map((entry) => (
            <ExperimentPaletteItem
              key={entry.type}
              payload={{ kind, type: entry.type, label: entry.label, hparams: entry.hparams }}
              variant={kind}
              title={entry.params.map((param) => param.name).join(', ')}
            >
              {entry.label}
            </ExperimentPaletteItem>
          ))}
        </PaletteSection>
      ))}

      <PaletteSection id="experiment.trainer" title="Trainer" forceOpen={searching}>
        <ExperimentPaletteItem payload={{ kind: 'trainer' }} variant="trainer" title="Training hyperparameters (lr, epochs, early stopping, ...)">
          Trainer
        </ExperimentPaletteItem>
      </PaletteSection>
    </PaletteShell>
  );
}

function ExperimentPaletteItem({
  payload,
  variant,
  title,
  children,
}: {
  payload: ExperimentDragPayload;
  variant: PaletteItemVariant;
  title: string;
  children: string;
}): JSX.Element {
  return (
    <PaletteItem mime={EXPERIMENT_DRAG_MIME} payload={payload} variant={variant} title={title}>
      {children}
    </PaletteItem>
  );
}
