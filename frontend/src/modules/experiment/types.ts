import type { GridValues } from '../../shared/paramGrid';

// A reference to one engine class + user-editable constructor params,
// looked up against a catalog list for extra display info. Datasets,
// evaluators, the trainer and the classical model's parts are all
// {ClassName: {kwargs}} in the raw config, so they share one node/panel
// implementation, distinguished only by `kind`.
export interface CatalogRefSpec {
  id: string;
  className: string;
  displayName: string;
  params: Record<string, unknown>;
  // Encoder only: its HParams class - a raw spec writes the params inside it,
  // {Encoder: {specs: $specs, hparams: {<hparams>: params}}}. null: the
  // constructor takes them next to specs.
  hparams?: string | null;
  // Steps and classifier: params searched over several values (see
  // classicalSearch.ts), apart from the fixed ones above.
  grid?: Record<string, GridValues>;
  // Classifier only: the PipelineClassifier options around it (cv, refit,
  // n_jobs, ...), written as they are.
  pipeline?: Record<string, unknown>;
  // Trainer only: the NNWrapper's training procedure around this TrainerConfig
  // ({SingleRun: {config}}, {RetrainOnValidation: {config, ...}}) - its class
  // and its other options, written as they are - and the adaptations of the
  // trained network to the test trials (NNWrapper.test_time, {Class: params}).
  procedure?: { className: string; params: Record<string, unknown> };
  testTime?: Record<string, unknown>[];
}

// Every node kind that references one engine class from a catalog. The
// classical ones are the parts of a classical model, in pipeline order: an
// encoder, any feature steps (scaling, selectors, ...), a classifier.
export const CLASSICAL_KINDS = ['encoder', 'step', 'classifier'] as const;
// 'epoching' cuts the dataset's recordings into the experiment's trials
// (preprocessing.trials.epoching: EventEpoching with its window, ...).
export const CATALOG_REF_KINDS = ['dataset', 'epoching', 'evaluator', 'trainer', ...CLASSICAL_KINDS] as const;

export type ClassicalKind = (typeof CLASSICAL_KINDS)[number];
export type CatalogRefKind = (typeof CATALOG_REF_KINDS)[number];

export function isCatalogRefKind(type: string | undefined): type is CatalogRefKind {
  return (CATALOG_REF_KINDS as readonly string[]).includes(type ?? '');
}

export function isClassicalKind(type: string | undefined): type is ClassicalKind {
  return (CLASSICAL_KINDS as readonly string[]).includes(type ?? '');
}

// What a classical node may take its input from: the encoder reads the
// signal (Start, the dataset, a preprocessing pipeline - anything outside
// the classical model), a step the encoder's features or the previous
// step's, and the classifier the last step's or the encoder's. Only these
// edges may end on a classical node, so the canvas always shows the model's
// actual data flow.
const CLASSICAL_INPUTS: Record<ClassicalKind, readonly ClassicalKind[]> = {
  encoder: [],
  step: ['encoder', 'step'],
  classifier: ['encoder', 'step'],
};

export function isAllowedClassicalInput(sourceType: string | undefined, targetKind: ClassicalKind): boolean {
  if (!isClassicalKind(sourceType)) return targetKind === 'encoder';
  return CLASSICAL_INPUTS[targetKind].includes(sourceType);
}

export interface CatalogRefNodeData {
  kind: CatalogRefKind;
  ref: CatalogRefSpec;
  onDelete: (id: string) => void;
}
