import { compactGrid, gridList } from './classicalSearch';
import type { CatalogRefSpec } from './types';
import type { GridValues } from '../../shared/paramGrid';
import {
  classSpec,
  isRecord,
  placeAnnotations,
  requireClassSpec,
  shortClassName,
  type AnnotatedSpec,
  type Params,
  type SpecSource,
} from '../../shared/specYaml';

// A classical model, as the engine builds it:
//
//   EncoderClassifierWrapper:
//     encoder: {CSPEncoder: {specs: $specs, hparams: {CSPHParams: {n_components: 6}}}}
//     classifier: {LDAClassifier: {}}                    # nothing before it, no search
//
//   EncoderClassifierWrapper:
//     encoder: {...}
//     classifier:
//       PipelineClassifier:
//         classifier: {SVMClassifier: {C: 1.0}}
//         steps:      [{StandardScaling: {}}, {KBestSelector: {score_func: f_classif}}]
//         param_grid: {kbestselector__k: [5, 50], clf__C: [0.1, 1]}
//         cv:         {StratifiedFolds: {n_splits: 5, shuffle: true, seed: 42}}
//
// On the canvas: an encoder node, one node per step, a classifier node. Each
// searched param's values stay on its own node (its grid); the classifier
// also holds PipelineClassifier's other options (cv, refit, ...).

export const ENCODER_CLASSIFIER_WRAPPER = 'EncoderClassifierWrapper';
const PIPELINE_CLASSIFIER = 'PipelineClassifier';
// PipelineClassifier's name for its classifier in param_grid.
const CLASSIFIER_STEP = 'clf';
// PipelineClassifier's steps when it is written without any.
const DEFAULT_STEPS: Params[] = [classSpec('StandardScaling')];

export interface ClassicalParts<T> {
  encoder: T;
  steps: T[];
  classifier: T;
}

// PipelineClassifier.step_names: each step by its lowercase class name, with
// -2, -3, ... for repeats.
export function stepNames(classNames: string[]): string[] {
  const names: string[] = [];
  for (const className of classNames) {
    const base = shortClassName(className).toLowerCase();
    let name = base;
    for (let n = 2; names.includes(name) || name === CLASSIFIER_STEP; n++) name = `${base}-${n}`;
    names.push(name);
  }
  return names;
}

// ── Nodes -> spec ────────────────────────────────────────────────────────────

export function classicalModelSpec({ encoder, steps, classifier }: ClassicalParts<CatalogRefSpec>): AnnotatedSpec<Params> {
  const parts = { encoder: encoderSpec(encoder), classifier: pipelineSpec(steps, classifier) };
  const encoderPart = placeAnnotations(parts.encoder, [ENCODER_CLASSIFIER_WRAPPER, 'encoder'], parts.encoder.spec);
  const classifierPart = placeAnnotations(parts.classifier, [ENCODER_CLASSIFIER_WRAPPER, 'classifier'], parts.classifier.spec);
  return {
    spec: classSpec(ENCODER_CLASSIFIER_WRAPPER, { encoder: encoderPart.spec, classifier: classifierPart.spec }),
    names: [],
    sources: [...encoderPart.sources, ...classifierPart.sources],
  };
}

function encoderSpec(encoder: CatalogRefSpec): AnnotatedSpec<Params> {
  const { className, hparams, params } = encoder;
  if (hparams) {
    return {
      spec: classSpec(className, { specs: '$specs', hparams: classSpec(hparams, params) }),
      names: [],
      sources: [{ path: [], nodeId: encoder.id, paramsPath: [className, 'hparams', hparams] }],
    };
  }
  return { spec: classSpec(className, { specs: '$specs', ...params }), names: [], sources: [{ path: [], nodeId: encoder.id, paramsPath: [className] }] };
}

function refSpec(ref: CatalogRefSpec): AnnotatedSpec<Params> {
  return { spec: classSpec(ref.className, ref.params), names: [], sources: [{ path: [], nodeId: ref.id, paramsPath: [ref.className] }] };
}

// The classifier on its own when nothing goes around it; otherwise inside a
// PipelineClassifier, with its steps always written out (an absent steps
// would mean PipelineClassifier's default, standardisation).
function pipelineSpec(steps: CatalogRefSpec[], classifier: CatalogRefSpec): AnnotatedSpec<Params> {
  const names = stepNames(steps.map((step) => step.className));
  const owners: [string, CatalogRefSpec][] = [...steps.map((step, index): [string, CatalogRefSpec] => [names[index], step]), [CLASSIFIER_STEP, classifier]];
  const paramGrid: Record<string, unknown[]> = {};
  const gridSources: SpecSource[] = [];
  for (const [stepName, owner] of owners) {
    for (const [param, values] of Object.entries(owner.grid ?? {})) {
      const key = `${stepName}__${param}`;
      paramGrid[key] = gridList(values);
      gridSources.push({ path: [PIPELINE_CLASSIFIER, 'param_grid', key], nodeId: owner.id, param });
    }
  }
  const options = classifier.pipeline ?? {};
  const own = refSpec(classifier);
  if (steps.length === 0 && Object.keys(paramGrid).length === 0 && Object.keys(options).length === 0) return own;

  const stepParts = steps.map((step, index) => {
    const part = refSpec(step);
    return placeAnnotations(part, [PIPELINE_CLASSIFIER, 'steps', index], part.spec);
  });
  const classifierPart = placeAnnotations(own, [PIPELINE_CLASSIFIER, 'classifier'], own.spec);
  return {
    spec: classSpec(PIPELINE_CLASSIFIER, {
      classifier: classifierPart.spec,
      steps: stepParts.map((part) => part.spec),
      ...(Object.keys(paramGrid).length > 0 ? { param_grid: paramGrid } : {}),
      ...options,
    }),
    names: [],
    sources: [
      // The pipeline's own options (cv, refit, ...) are the classifier node's.
      { path: [PIPELINE_CLASSIFIER], nodeId: classifier.id, paramsPath: [PIPELINE_CLASSIFIER] },
      ...classifierPart.sources,
      ...stepParts.flatMap((part) => part.sources),
      ...gridSources,
    ],
  };
}

// ── Spec -> nodes ────────────────────────────────────────────────────────────

export type ParsedRef = Omit<CatalogRefSpec, 'id'>;

// args: EncoderClassifierWrapper's {encoder, classifier}.
export function parseClassicalModel(args: Params): ClassicalParts<ParsedRef> {
  const { encoder, classifier, ...rest } = args;
  rejectUnknown(rest, ENCODER_CLASSIFIER_WRAPPER);
  const [classifierClass, classifierArgs] = requireClassSpec(classifier, `${ENCODER_CLASSIFIER_WRAPPER}'s classifier`);
  if (shortClassName(classifierClass) !== PIPELINE_CLASSIFIER) {
    return { encoder: parseEncoder(encoder), steps: [], classifier: parseRef(classifier, 'The classifier') };
  }

  const { classifier: inner, steps = DEFAULT_STEPS, param_grid: paramGrid = {}, ...pipeline } = classifierArgs;
  if (!Array.isArray(steps)) throw new Error(`${PIPELINE_CLASSIFIER}'s steps must be a list of {StepClass: {params}}.`);
  if (!isRecord(paramGrid)) throw new Error(`${PIPELINE_CLASSIFIER}'s param_grid must be a mapping {<step>__<param>: [values]}.`);
  const parsedSteps = steps.map((step, index) => parseRef(step, `Step ${index + 1}`));
  const parsedClassifier: ParsedRef = { ...parseRef(inner, `${PIPELINE_CLASSIFIER}'s classifier`), pipeline: structuredClone(pipeline) };

  // Each param_grid key back onto the node whose param it searches.
  const names = stepNames(parsedSteps.map((step) => step.className));
  for (const [key, values] of Object.entries(paramGrid)) {
    const [stepName, ...rest] = key.split('__');
    const param = rest.join('__');
    const owner = stepName === CLASSIFIER_STEP ? parsedClassifier : parsedSteps[names.indexOf(stepName)];
    if (!owner || !param) {
      throw new Error(`param_grid key "${key}" is not <step>__<param> for a step of this pipeline: ${[...names, CLASSIFIER_STEP].join(', ')}.`);
    }
    if (!Array.isArray(values)) throw new Error(`param_grid["${key}"] must be a list of values.`);
    owner.grid = { ...owner.grid, [param]: compactGrid(structuredClone(values)) as GridValues };
  }
  return { encoder: parseEncoder(encoder), steps: parsedSteps, classifier: parsedClassifier };
}

function parseRef(value: unknown, what: string): ParsedRef {
  const [className, params] = requireClassSpec(value, what);
  // structuredClone: a YAML alias would otherwise share one params object
  // between nodes (see fragment-builder/yamlSync.ts).
  return { className, displayName: className, params: structuredClone(params) };
}

// {Encoder: {specs: $specs, hparams: {HParams: params}}}, or {Encoder: {specs, ...params}}.
function parseEncoder(value: unknown): ParsedRef {
  const [className, { specs: _specs, hparams, ...params }] = requireClassSpec(value, `${ENCODER_CLASSIFIER_WRAPPER}'s encoder`);
  if (hparams === undefined) return { className, displayName: className, hparams: null, params: structuredClone(params) };
  rejectUnknown(params, className);
  const [hparamsClass, hparamsParams] = requireClassSpec(hparams, `${className}'s hparams`);
  return { className, displayName: className, hparams: hparamsClass, params: structuredClone(hparamsParams) };
}

function rejectUnknown(rest: Params, owner: string): void {
  const keys = Object.keys(rest);
  if (keys.length > 0) throw new Error(`The canvas can't show ${owner}'s ${keys.join(', ')} yet.`);
}
