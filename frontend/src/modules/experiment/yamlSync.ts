import type { Edge, Node } from 'reactflow';

import { compileGraphAsync, compiledToGraph, deserializeEdges, START_NODE_ID } from '../fragment-builder/graph';
import { fragmentModelSpec, parseFragmentModel } from '../fragment-builder/yamlSync';
import type { BlockNodeData, CompiledBlock } from '../fragment-builder/types';
import { getReferencedPreprocessingModel } from '../../shared/api/preprocessing';
import type { ModelSummary } from '../../shared/api/fragment';
import {
  classSpec,
  parseSpecYaml,
  placeAnnotations,
  requireClassSpec,
  shortClassName,
  specYamlText,
  type Params,
  type SpecName,
  type SpecPath,
  type SpecSource,
} from '../../shared/specYaml';
import { compilePreprocessingGraph, deserializePreprocessingNodes, preprocessingSection, type PipelineStages } from '../preprocessing/graph';
import { classicalModelSpec, ENCODER_CLASSIFIER_WRAPPER, parseClassicalModel, type ParsedRef } from './classicalModel';
import { classicalChain, ensureStartNode, isArchNode, makeCatalogRefNode, PREPROCESSING_REF_NODE_TYPE, reachableFromStart } from './graph';
import { isClassicalKind, type CatalogRefNodeData, type CatalogRefSpec, type ClassicalKind } from './types';

// The combined Experiment YAML is split by top-level key, one per domain,
// matching what the engine's own loaders expect: DatasetYamlLoader reads
// raw['dataset'], PreprocessingYamlLoader raw['preprocessing'],
// EvaluationYamlLoader raw['evaluation'] and ModelYamlLoader raw['model'].
// The preprocessing section is how the trials are made from the dataset's
// recordings - the linked pipeline's stages around the Epoching node's step -
// and what runs on each split (see preprocessing/graph.ts preprocessingSection).
// The model is the engine's raw spec of one of two models (the engine takes
// any IModel there; the canvas draws these two):
//   - a neural network: NNWrapper of a FragmentModel (the arch blocks, see
//     fragment-builder/yamlSync.ts), trained by a procedure around a
//     TrainerConfig (both the Trainer node's), optionally adapted to the test
//     trials (test_time, the Trainer node's too);
//   - a classical model: EncoderClassifierWrapper (see classicalModel.ts).
interface RawExperimentYaml {
  seed?: unknown;
  dataset?: unknown;
  preprocessing?: { trials?: { epoching?: unknown } };
  evaluation?: unknown;
  model?: unknown;
}

const NN_WRAPPER = 'NNWrapper';
const NN_MODEL_PATH: SpecPath = ['model', NN_WRAPPER, 'nn_model'];
const TRAINING_PATH: SpecPath = ['model', NN_WRAPPER, 'training'];
const TEST_TIME_PATH: SpecPath = ['model', NN_WRAPPER, 'test_time'];
const EPOCHING_PATH: SpecPath = ['preprocessing', 'trials', 'epoching'];
// The run's global seed (the engine's default, 42, when absent): an option of the
// whole experiment, so the Start node's.
const SEED_KEY = 'seed';
// The procedure a Trainer node trains by when it names none: one run.
const DEFAULT_PROCEDURE = 'SingleRun';

export interface ExperimentCompileResult {
  yamlConfig: Record<string, unknown>;
  // The '# group:' names of the model's saved groups and folds, for the YAML text.
  names: SpecName[];
  // The node behind each part of the config, to pin validation issues to it.
  sources: SpecSource[];
  error: string | null;
}

export async function compileExperimentGraph(nodes: Node[], edges: Edge[]): Promise<ExperimentCompileResult> {
  // Only what's reachable from Start counts - a disconnected block of any
  // kind is just parked (kept, params intact) rather than compiled, so
  // swapping in a candidate dataset/model/etc. is "disconnect one, connect
  // the other" instead of delete-and-rebuild-from-scratch.
  const reachable = reachableFromStart(nodes, edges);
  const activeOfKind = (kind: string): Node<CatalogRefNodeData>[] =>
    nodes.filter((node): node is Node<CatalogRefNodeData> => node.type === kind && reachable.has(node.id));
  const datasetNodes = activeOfKind('dataset');
  const epochingNodes = activeOfKind('epoching');
  const evaluatorNodes = activeOfKind('evaluator');
  const trainerNodes = activeOfKind('trainer');
  const preprocessingRefNodes = nodes.filter((node) => node.type === PREPROCESSING_REF_NODE_TYPE && reachable.has(node.id));
  const classicalNodes = nodes.filter((node) => isClassicalKind(node.type) && reachable.has(node.id));

  // An arch node counts as active the same way everything else does: reachable
  // from Start through *any* edges, including via a dataset/preprocessor/
  // trainer/evaluator hub (that's the natural "Start -> Dataset -> Preprocessor
  // -> Model -> Trainer -> Eval" chain some people prefer to draw). What it
  // does NOT get from those hops is a real predecessor layer, so below, any
  // active arch node with no incoming edge from *another active arch node*
  // is treated as its own root and wired with a direct synthetic Start edge
  // - same idea as a real Parallel section's branches, just derived instead
  // of hand-drawn.
  const activeArchNodes = nodes.filter((node) => isArchNode(node) && reachable.has(node.id)) as Node<BlockNodeData>[];
  const startNode = nodes.find((node) => node.id === START_NODE_ID) as Node<BlockNodeData> | undefined;

  const config: Record<string, unknown> = {};
  const names: SpecName[] = [];
  const sources: SpecSource[] = [];
  const result = (error: string | null): ExperimentCompileResult => ({ yamlConfig: config, names, sources, error });

  const seed = startNode?.data.block.params[SEED_KEY];
  if (seed !== undefined) {
    config[SEED_KEY] = seed;
    sources.push({ path: [SEED_KEY], nodeId: START_NODE_ID });
  }
  config.dataset = refSection('dataset', datasetNodes, sources);
  config.evaluation = refSection('evaluation', evaluatorNodes, sources);
  if (config.dataset === undefined) delete config.dataset;
  if (config.evaluation === undefined) delete config.evaluation;

  // A parked candidate touching the live graph by any edge is active too (see
  // reachableFromStart), so two of a kind that has one place in the config is
  // an error rather than a silent pick of the first.
  if (preprocessingRefNodes.length > 1) return result('More than one preprocessing pipeline connected to Start - an experiment prepares its trials one way; disconnect the others.');
  if (trainerNodes.length > 1) return result('More than one Trainer connected to Start - the network trains one way; disconnect the others.');

  let stages: PipelineStages | null = null;
  if (preprocessingRefNodes.length === 1) {
    const node = preprocessingRefNodes[0];
    const savedModelId = Number((node.data as BlockNodeData).block.params.savedModelId);
    if (Number.isFinite(savedModelId)) {
      try {
        const detail = await getReferencedPreprocessingModel(savedModelId);
        const refNodes = deserializePreprocessingNodes(detail.nodes, () => undefined);
        const refEdges = deserializeEdges(detail.edges);
        const compiled = await compilePreprocessingGraph(refNodes, refEdges);
        if (compiled.error) return result(`In preprocessing pipeline "${detail.name}": ${compiled.error}`);
        if (!compiled.isComplete) return result(`"${detail.name}" is a group of steps, not a pipeline: link a pipeline with Recordings, Trials and Split.`);
        stages = compiled;
        sources.push({ path: ['preprocessing'], nodeId: node.id });
      } catch (err) {
        return result(`Failed to load preprocessing pipeline: ${err instanceof Error ? err.message : 'unknown error'}`);
      }
    }
  }
  if (epochingNodes.length > 1) return result('More than one Epoching connected to Start - an experiment cuts its trials one way; disconnect the others.');
  if (epochingNodes.length === 1) {
    const epoching = epochingNodes[0];
    config.preprocessing = preprocessingSection(stages, classSpec(epoching.data.ref.className, epoching.data.ref.params));
    sources.push({ path: EPOCHING_PATH, nodeId: epoching.id, paramsPath: [...EPOCHING_PATH, epoching.data.ref.className] });
  }

  if (classicalNodes.length > 0) {
    if (activeArchNodes.length > 0 || trainerNodes.length > 0) {
      return result('A model is either a neural network (blocks and a Trainer) or classical (Encoder, Steps, Classifier) - disconnect one of them.');
    }
    const chain = classicalChain(nodes, edges, reachable);
    if ('error' in chain) return result(chain.error);
    const classical = classicalModelSpec(chain);
    const model = placeAnnotations(classical, ['model'], classical.spec);
    config.model = model.spec;
    sources.push(...model.sources);
  } else if (startNode && activeArchNodes.length > 0) {
    const activeArchIds = new Set(activeArchNodes.map((node) => node.id));
    const pureArchEdges = edges.filter((edge) => activeArchIds.has(edge.source) && activeArchIds.has(edge.target));
    const hasArchIncoming = new Set(pureArchEdges.map((edge) => edge.target));
    const roots = activeArchNodes.filter((node) => !hasArchIncoming.has(node.id));
    const syntheticStartEdges: Edge[] = roots.map((node) => ({ id: `start-${node.id}`, source: START_NODE_ID, target: node.id }));

    // Same compiler the Model Editor uses, anchored at the same real Start
    // node - fed only the nodes/edges already established as active above,
    // so a genuinely parked/disconnected candidate architecture was already
    // excluded before reaching here and can't trigger its "N block(s) not
    // connected to Start" validation.
    const { compiled, error } = await compileGraphAsync([startNode, ...activeArchNodes], [...syntheticStartEdges, ...pureArchEdges]);
    if (error) return result(error);
    if (compiled.length === 0) return result('No model connected to Start.');
    config.model = networkModelSpec(compiled, trainerNodes[0]?.data.ref ?? null, names, sources);
  }

  // A structurally valid but practically useless config (no dataset, no
  // model) would otherwise sail through as "success" here and only fail
  // deep inside training with an opaque backend error - catching the two
  // obvious cases at compile time means the message shows up right in the
  // toolbar, before Train is even clicked.
  if (datasetNodes.length === 0) return result('No dataset connected to Start.');
  if (epochingNodes.length === 0) {
    return result("No Epoching connected to Start - the experiment reads the dataset's recordings and needs a step that cuts them into trials (e.g. EventEpoching, with its window).");
  }
  if (config.model === undefined) return result('No model connected to Start.');
  return result(null);
}

// A dataset/evaluation section: one {Class: params}, or a list of them.
function refSection(section: string, nodes: Node<CatalogRefNodeData>[], sources: SpecSource[]): unknown {
  if (nodes.length === 0) return undefined;
  const one = nodes.length === 1;
  nodes.forEach((node, index) => {
    const path: SpecPath = one ? [section] : [section, index];
    sources.push({ path, nodeId: node.id, paramsPath: [...path, node.data.ref.className] });
  });
  const entries = nodes.map((node) => classSpec(node.data.ref.className, node.data.ref.params));
  return one ? entries[0] : entries;
}

// NNWrapper: the arch blocks as its FragmentModel; the Trainer node's
// procedure around its TrainerConfig as its training, and its test-time
// adaptations (without a Trainer node, the engine's defaults).
//
//   NNWrapper:
//     nn_model: {FragmentModel: {...}}
//     training: {RetrainOnValidation: {config: {TrainerConfig: {...}}, monitor_on: validation, ...}}
//     test_time: [{BatchNormOnTest: {}}]
function networkModelSpec(compiled: CompiledBlock[], trainer: CatalogRefSpec | null, names: SpecName[], sources: SpecSource[]): Params {
  const arch = fragmentModelSpec(compiled);
  const nnModel = placeAnnotations(arch, NN_MODEL_PATH, arch.spec);
  names.push(...nnModel.names);
  sources.push(...nnModel.sources);
  if (!trainer) return classSpec(NN_WRAPPER, { nn_model: nnModel.spec });

  const procedure = trainer.procedure ?? { className: DEFAULT_PROCEDURE, params: {} };
  const procedurePath: SpecPath = [...TRAINING_PATH, procedure.className];
  const configPath: SpecPath = [...procedurePath, 'config'];
  sources.push(
    { path: TRAINING_PATH, nodeId: trainer.id, paramsPath: procedurePath },
    { path: configPath, nodeId: trainer.id, paramsPath: [...configPath, trainer.className] },
  );
  const testTime = trainer.testTime ?? [];
  if (testTime.length > 0) sources.push({ path: TEST_TIME_PATH, nodeId: trainer.id });
  return classSpec(NN_WRAPPER, {
    nn_model: nnModel.spec,
    training: classSpec(procedure.className, { config: classSpec(trainer.className, trainer.params), ...procedure.params }),
    ...(testTime.length > 0 ? { test_time: testTime } : {}),
  });
}

export function experimentYamlText(config: Record<string, unknown>, names: SpecName[]): string {
  return specYamlText(config, names);
}

// ── YAML -> graph ────────────────────────────────────────────────────────────
// Of the preprocessing section, only the epoching step comes back (as the
// Epoching node): the rest is the linked pipeline's, which this YAML can't
// point back to (it holds no saved-model id). Editing the pipeline itself
// happens on its own canvas.

export async function yamlTextToExperimentGraph(
  text: string,
  savedModels: ModelSummary[],
  onDelete: (id: string) => void,
): Promise<{ nodes: Node[]; edges: Edge[] }> {
  const { value, names } = parseSpecYaml(text);
  const parsed = value as RawExperimentYaml | null;

  const datasetNodes = parseRefSection('dataset', parsed?.dataset, onDelete);
  const epochingNodes = parseRefSection('epoching', parsed?.preprocessing?.trials?.epoching, onDelete);
  const evaluatorNodes = parseRefSection('evaluator', parsed?.evaluation, onDelete);
  const model: { nodes: Node[]; edges: Edge[] } = { nodes: [], edges: [] };
  const trainerNodes: Node[] = [];

  if (parsed?.model !== undefined && parsed.model !== null) {
    const [className, args] = requireClassSpec(parsed.model, 'The model');
    if (shortClassName(className) === NN_WRAPPER) {
      const { nn_model: nnModel, training, test_time: testTime, ...rest } = args;
      if (Object.keys(rest).length > 0) throw new Error(`The canvas can't show ${NN_WRAPPER}'s ${Object.keys(rest).join(', ')} yet.`);
      // The arch reuses the Model Editor's own parser and layout, which
      // anchor at a Start node - dropped here, the experiment has its own.
      const { compiled, options } = await parseFragmentModel(nnModel, { names, savedModels }, ['model', className, 'nn_model']);
      if (Object.keys(options).length > 0) {
        throw new Error(`An experiment's network has no options of its own (${Object.keys(options).join(', ')}): set them in the saved model's Model options.`);
      }
      const graph = compiledToGraph(compiled, onDelete);
      model.nodes.push(...graph.nodes.filter((node) => node.id !== START_NODE_ID));
      model.edges.push(...graph.edges.filter((edge) => edge.source !== START_NODE_ID));
      if (testTime !== undefined && testTime !== null && !Array.isArray(testTime)) {
        throw new Error(`${NN_WRAPPER}'s test_time must be a list of {Adaptation: {params}}.`);
      }
      if (training !== undefined && training !== null) {
        trainerNodes.push(parseTraining(training, (testTime ?? []) as Record<string, unknown>[], onDelete));
      } else if (Array.isArray(testTime) && testTime.length > 0) {
        throw new Error(`The canvas keeps ${NN_WRAPPER}'s test_time on its Trainer node: give it a training too.`);
      }
    } else if (shortClassName(className) === ENCODER_CLASSIFIER_WRAPPER) {
      const parts = parseClassicalModel(args);
      const chain: [ClassicalKind, ParsedRef][] = [['encoder', parts.encoder], ...parts.steps.map((step): [ClassicalKind, ParsedRef] => ['step', step]), ['classifier', parts.classifier]];
      const nodes = chain.map(([kind, ref], index) => makeCatalogRefNode(kind, ref, { x: index * 220, y: 0 }, onDelete));
      model.nodes.push(...nodes);
      model.edges.push(...nodes.slice(1).map((node, index) => ({ id: `${nodes[index].id}-${node.id}`, source: nodes[index].id, target: node.id })));
    } else {
      throw new Error(`The canvas draws an ${NN_WRAPPER} of blocks or an ${ENCODER_CLASSIFIER_WRAPPER}, got ${className}.`);
    }
  }

  const sidebar = [...datasetNodes, ...epochingNodes, ...evaluatorNodes, ...trainerNodes];
  sidebar.forEach((node, index) => {
    node.position = { x: -260, y: index * 90 };
  });

  // Everything just parsed out of YAML text is, by definition, meant to be
  // active - ensureStartNode wires a fresh Start to all of it, the same
  // "reproduce full activity" rule used for migrating old saved experiments.
  const graph = ensureStartNode([...sidebar, ...model.nodes], model.edges);
  if (parsed?.seed !== undefined && parsed.seed !== null) {
    const start = graph.nodes.find((node) => node.id === START_NODE_ID) as Node<BlockNodeData>;
    start.data.block.params = { ...start.data.block.params, [SEED_KEY]: parsed.seed };
  }
  return graph;
}

// The Trainer node of an NNWrapper's training ({Procedure: {config: {TrainerConfig: ...}, ...}}).
function parseTraining(training: unknown, testTime: Record<string, unknown>[], onDelete: (id: string) => void): Node<CatalogRefNodeData> {
  const [procedureClass, { config, ...procedureParams }] = requireClassSpec(training, `${NN_WRAPPER}'s training`);
  if (config === undefined || config === null) {
    throw new Error(`The canvas shows ${NN_WRAPPER}'s training through its config: give ${procedureClass} one ({TrainerConfig: {...}}).`);
  }
  const [trainerClass, trainerParams] = requireClassSpec(config, `${procedureClass}'s config`);
  return makeCatalogRefNode(
    'trainer',
    {
      className: trainerClass,
      displayName: 'Trainer',
      params: structuredClone(trainerParams),
      procedure: { className: procedureClass, params: structuredClone(procedureParams) },
      ...(testTime.length > 0 ? { testTime: structuredClone(testTime) } : {}),
    },
    { x: 0, y: 0 },
    onDelete,
  );
}

const SECTION_LABELS: Record<'dataset' | 'epoching' | 'evaluator', string> = { dataset: 'dataset', epoching: 'epoching', evaluator: 'evaluation' };

function parseRefSection(kind: 'dataset' | 'epoching' | 'evaluator', raw: unknown, onDelete: (id: string) => void): Node<CatalogRefNodeData>[] {
  if (raw === null || raw === undefined) return [];
  const entries = Array.isArray(raw) ? raw : [raw];
  return entries.map((entry) => {
    const [className, params] = requireClassSpec(entry, `Each "${SECTION_LABELS[kind]}" entry`);
    // Defensive clone - a YAML alias could make two entries resolve to the
    // same object in memory (see fragment-builder/yamlSync.ts).
    return makeCatalogRefNode(kind, { className, displayName: className, params: structuredClone(params) }, { x: 0, y: 0 }, onDelete);
  });
}
