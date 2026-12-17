import * as YAML from 'yaml';
import type { Edge, Node } from 'reactflow';

import { ENGINE_YAML_OPTIONS } from '../../shared/engineYaml';
import { makeStartNode } from '../fragment-builder/graph';
import type { BlockNodeData } from '../fragment-builder/types';
import {
  makeAnchorNode,
  makeStepNode,
  RECORDINGS_NODE_ID,
  SPLIT_NODE_ID,
  TRIALS_NODE_ID,
  type PreprocessingCompileResult,
  type PreprocessingStep,
} from './graph';

const SLOT_WIDTH = 260;

// A complete pipeline's YAML mirrors the engine's preprocessing section
// (src/preprocessing/yaml/loader.py) without its epoching step, which each
// experiment adds with its own window:
//
//   preprocessing:
//     trials:
//       on_recordings: [...]    # the Recordings anchor's chain
//       on_trials: [...]        # the Trials anchor's chain
//     split: [...]              # the Split anchor's chain
//
// A group (generic Start) has no standalone meaning to that loader - its
// mirror uses an informal 'steps:' list instead, just for readability.
interface RawPreprocessingYaml {
  preprocessing?: { trials?: { on_recordings?: unknown[]; on_trials?: unknown[] }; split?: unknown[] };
  steps?: unknown[];
}

export function preprocessingResultToYamlConfig(result: PreprocessingCompileResult): Record<string, unknown> {
  if (result.flatSteps) {
    return { steps: result.flatSteps.map(stepToYamlEntry) };
  }
  const trials: Record<string, unknown> = {};
  if (result.recordings) trials.on_recordings = result.recordings.map(stepToYamlEntry);
  if (result.trials) trials.on_trials = result.trials.map(stepToYamlEntry);
  const preprocessing: Record<string, unknown> = { trials };
  if (result.split) preprocessing.split = result.split.map(stepToYamlEntry);
  return { preprocessing };
}

export function preprocessingYamlText(config: Record<string, unknown>): string {
  const text = YAML.stringify(config, ENGINE_YAML_OPTIONS);
  return 'preprocessing' in config ? `# The experiment adds the epoching step (how its trials are cut) to trials.\n${text}` : text;
}

function stepToYamlEntry(step: PreprocessingStep): Record<string, unknown> {
  return { [step.className]: step.params };
}

// ── YAML -> graph ────────────────────────────────────────────────────────────

export function yamlTextToPreprocessingGraph(
  text: string,
  onDelete: (id: string) => void,
): { nodes: Node<BlockNodeData>[]; edges: Edge[] } {
  const parsed = YAML.parse(text) as RawPreprocessingYaml | null;

  if (Array.isArray(parsed?.steps)) {
    const start = makeStartNode();
    return chainFrom(start, parsed.steps.map(parseStepEntry), onDelete);
  }

  const trials = parsed?.preprocessing?.trials;
  if (trials && 'epoching' in trials) {
    throw new Error("A pipeline has no epoching step: each experiment cuts its trials with its own (its Epoching node).");
  }
  const chains = [
    chainFrom(makeAnchorNode(RECORDINGS_NODE_ID), parseStepList(trials?.on_recordings), onDelete),
    chainFrom(makeAnchorNode(TRIALS_NODE_ID), parseStepList(trials?.on_trials), onDelete),
    chainFrom(makeAnchorNode(SPLIT_NODE_ID), parseStepList(parsed?.preprocessing?.split), onDelete),
  ];
  return { nodes: chains.flatMap((chain) => chain.nodes), edges: chains.flatMap((chain) => chain.edges) };
}

function chainFrom(
  anchor: Node<BlockNodeData>,
  steps: PreprocessingStep[],
  onDelete: (id: string) => void,
): { nodes: Node<BlockNodeData>[]; edges: Edge[] } {
  const nodes: Node<BlockNodeData>[] = [anchor];
  const edges: Edge[] = [];
  let prevId = anchor.id;
  let xCursor = anchor.position.x + SLOT_WIDTH;

  steps.forEach((step) => {
    const node = makeStepNode(step.className, step.params, { x: xCursor, y: anchor.position.y }, onDelete);
    nodes.push(node);
    edges.push({ id: `e-${prevId}-${node.id}`, source: prevId, target: node.id });
    prevId = node.id;
    xCursor += SLOT_WIDTH;
  });

  return { nodes, edges };
}

// A stage's list of steps ([{ClassName: {params}}, ...]); an absent stage is empty.
export function parseStepList(list: unknown): PreprocessingStep[] {
  return Array.isArray(list) ? list.map(parseStepEntry) : [];
}

function parseStepEntry(item: unknown): PreprocessingStep {
  if (item === null || typeof item !== 'object' || Array.isArray(item)) {
    throw new Error('Each preprocessing step must be a single-key mapping, e.g. "ZScoreNormalizer: {}".');
  }
  const record = item as Record<string, unknown>;
  const keys = Object.keys(record);
  if (keys.length !== 1) {
    throw new Error('Each preprocessing step must have exactly one key (the class name).');
  }
  const value = record[keys[0]];
  const params = value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : {};
  // Defensive clone - see the matching comment in fragment-builder/yamlSync.ts.
  return { className: keys[0], params: structuredClone(params) };
}
