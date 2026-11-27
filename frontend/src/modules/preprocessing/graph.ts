import type { Edge, Node } from 'reactflow';

import { deserializeEdges, GROUP_NODE_TYPE, makeStartNode, START_NODE_ID } from '../fragment-builder/graph';
import { makeId } from '../fragment-builder/ids';
import { getReferencedPreprocessingModel } from '../../shared/api/preprocessing';
import type { BlockNodeData } from '../fragment-builder/types';

// A complete pipeline has three fixed anchors instead of a single Start, one
// per place the engine runs a step (src/preprocessing/yaml/loader.py): on
// the continuous recordings, before the trials are cut ('trials.on_recordings');
// on the trials once they are cut ('trials.on_trials'); and on each
// train/test split ('split'). A step belongs to a stage when it is chained
// from that stage's anchor; an unconnected step is in none yet. How the
// trials are cut - the epoching step, with its window - is the experiment's,
// not the pipeline's, so one pipeline serves any window.
export const RECORDINGS_NODE_ID = 'recordings';
export const TRIALS_NODE_ID = 'trials';
export const SPLIT_NODE_ID = 'split';
export const PIPELINE_ANCHOR_IDS: readonly string[] = [RECORDINGS_NODE_ID, TRIALS_NODE_ID, SPLIT_NODE_ID];
const ANCHOR_IDS: ReadonlySet<string> = new Set([...PIPELINE_ANCHOR_IDS, START_NODE_ID]);
const ANCHOR_LABELS: Record<string, string> = { recordings: 'Recordings', trials: 'Trials', split: 'Split' };
const ANCHOR_ROWS: Record<string, number> = { recordings: 0, trials: 160, split: 320 };

export function isPipelineAnchor(type: string | undefined): boolean {
  return PIPELINE_ANCHOR_IDS.includes(type ?? '');
}

export function makeAnchorNode(id: string): Node<BlockNodeData> {
  return {
    id,
    type: id,
    position: { x: 0, y: ANCHOR_ROWS[id] },
    deletable: false,
    data: { block: { id, type: ANCHOR_LABELS[id], params: {} }, onDelete: () => undefined },
  };
}

export function makePipelineAnchors(): Node<BlockNodeData>[] {
  return PIPELINE_ANCHOR_IDS.map(makeAnchorNode);
}

export interface PreprocessingStep {
  className: string;
  params: Record<string, unknown>;
}

// A complete pipeline's steps by stage (null: that anchor is absent); a group
// (rooted at a generic Start) is one open-ended sequence of steps instead.
export interface PipelineStages {
  recordings: PreprocessingStep[] | null;
  trials: PreprocessingStep[] | null;
  split: PreprocessingStep[] | null;
}

export interface PreprocessingCompileResult extends PipelineStages {
  // True when the tab is rooted at the three anchors - a complete,
  // standalone pipeline. False means it's rooted at a single generic Start
  // instead - an open-ended reusable step sequence.
  isComplete: boolean;
  flatSteps: PreprocessingStep[] | null;
  error: string | null;
}

const NO_STAGES: PipelineStages = { recordings: null, trials: null, split: null };

export async function compilePreprocessingGraph(nodes: Node<BlockNodeData>[], edges: Edge[]): Promise<PreprocessingCompileResult> {
  const byId = new Map(nodes.map((node) => [node.id, node]));
  const outgoing = new Map<string, string[]>();
  edges.forEach((edge) => outgoing.set(edge.source, [...(outgoing.get(edge.source) ?? []), edge.target]));

  const anchors = PIPELINE_ANCHOR_IDS.filter((id) => byId.has(id));
  const hasStart = byId.has(START_NODE_ID);
  const isComplete = anchors.length === PIPELINE_ANCHOR_IDS.length;

  if (hasStart && anchors.length > 0) {
    return { isComplete: false, ...NO_STAGES, flatSteps: null, error: 'A group cannot mix a generic Start with the Recordings/Trials/Split anchors.' };
  }
  if (hasStart) {
    const { steps, error } = await walkChain(START_NODE_ID, byId, outgoing, new Set());
    return { isComplete: false, ...NO_STAGES, flatSteps: steps, error };
  }

  const stages: PipelineStages = { ...NO_STAGES };
  for (const anchor of anchors) {
    const result = await walkChain(anchor, byId, outgoing, new Set());
    if (result.error) return { isComplete, ...NO_STAGES, flatSteps: null, error: `${ANCHOR_LABELS[anchor]}: ${result.error}` };
    stages[anchor as keyof PipelineStages] = result.steps;
  }
  return { isComplete, ...stages, flatSteps: null, error: null };
}

// The engine's preprocessing section for a pipeline's stages and the
// experiment's epoching step ({EventEpoching: {tmin, tmax}}, ...):
//
//   trials: {on_recordings: [...], epoching: {...}, on_trials: [...]}
//   split: [...]
//
// An empty stage is left out, as the engine's own examples write it.
export function preprocessingSection(stages: PipelineStages | null, epoching: Record<string, unknown>): Record<string, unknown> {
  const specs = (steps: PreprocessingStep[] | null): Record<string, unknown>[] => (steps ?? []).map((step) => ({ [step.className]: step.params }));
  const onRecordings = specs(stages?.recordings ?? null);
  const onTrials = specs(stages?.trials ?? null);
  const split = specs(stages?.split ?? null);
  return {
    trials: {
      ...(onRecordings.length > 0 ? { on_recordings: onRecordings } : {}),
      epoching,
      ...(onTrials.length > 0 ? { on_trials: onTrials } : {}),
    },
    ...(split.length > 0 ? { split } : {}),
  };
}

async function walkChain(
  anchorId: string,
  byId: Map<string, Node<BlockNodeData>>,
  outgoing: Map<string, string[]>,
  visitedModelIds: Set<number>,
): Promise<{ steps: PreprocessingStep[]; error: string | null }> {
  const steps: PreprocessingStep[] = [];
  const seen = new Set<string>([anchorId]);
  let current = anchorId;

  for (;;) {
    const nexts = outgoing.get(current) ?? [];
    if (nexts.length === 0) break;
    if (nexts.length > 1) {
      return { steps, error: 'Preprocessing pipelines are a straight chain - a step cannot branch into more than one next step.' };
    }
    const [nextId] = nexts;
    if (seen.has(nextId)) return { steps, error: 'Cycle detected in the preprocessing chain.' };
    const node = byId.get(nextId);
    if (!node) return { steps, error: 'Connection points to a step that no longer exists.' };
    seen.add(nextId);

    if (node.type === GROUP_NODE_TYPE) {
      const expanded = await expandGroupStep(node, visitedModelIds);
      if (expanded.error) return { steps, error: expanded.error };
      steps.push(...(expanded.steps ?? []));
    } else {
      steps.push({ className: node.data.block.type, params: node.data.block.params });
    }
    current = nextId;
  }
  return { steps, error: null };
}

async function expandGroupStep(
  node: Node<BlockNodeData>,
  visitedModelIds: Set<number>,
): Promise<{ steps?: PreprocessingStep[]; error?: string }> {
  const savedModelId = Number(node.data.block.params.savedModelId);
  if (!Number.isFinite(savedModelId)) {
    return { error: `Group "${node.data.block.type}" has no saved model reference.` };
  }
  if (visitedModelIds.has(savedModelId)) {
    return { error: `Circular reference: "${node.data.block.type}" refers back to a group that contains it.` };
  }

  let detail;
  try {
    detail = await getReferencedPreprocessingModel(savedModelId);
  } catch (err) {
    return { error: `Failed to load group "${node.data.block.type}": ${err instanceof Error ? err.message : 'unknown error'}` };
  }

  const groupNodes = deserializePreprocessingNodes(detail.nodes, () => undefined);
  const groupEdges = deserializeEdges(detail.edges);
  const groupStart = groupNodes.find((n) => n.id === START_NODE_ID);
  if (!groupStart) return { error: `Group "${detail.name}" has no Start node.` };

  const groupById = new Map(groupNodes.map((n) => [n.id, n]));
  const groupOutgoing = new Map<string, string[]>();
  groupEdges.forEach((edge) => groupOutgoing.set(edge.source, [...(groupOutgoing.get(edge.source) ?? []), edge.target]));

  const nextVisited = new Set(visitedModelIds);
  nextVisited.add(savedModelId);
  const sub = await walkChain(START_NODE_ID, groupById, groupOutgoing, nextVisited);
  if (sub.error) return { error: `Inside group "${detail.name}": ${sub.error}` };
  return { steps: sub.steps };
}

// ── Group selection (linear-only: no Parallel/Merge exists here, so unlike
// the Model Editor's version, more than one entry point is also a hard
// error, not just more than one exit) ─────────────────────────────────────

export interface PreprocessingGroupSelectionPrep {
  internalNodes: Node<BlockNodeData>[];
  internalEdges: Edge[];
  incomingBoundaryEdges: Edge[];
  outgoingBoundaryEdges: Edge[];
  error: string | null;
}

export function preparePreprocessingGroupSelection(
  nodes: Node<BlockNodeData>[],
  edges: Edge[],
  selectedIds: Set<string>,
): PreprocessingGroupSelectionPrep {
  const empty = { internalNodes: [], internalEdges: [], incomingBoundaryEdges: [], outgoingBoundaryEdges: [] };

  if (selectedIds.size === 0) {
    return { ...empty, error: 'Select at least one step first.' };
  }
  for (const anchorId of ANCHOR_IDS) {
    if (selectedIds.has(anchorId)) {
      return { ...empty, error: 'Recordings, Trials, Split and Start cannot be part of a group.' };
    }
  }

  const internalNodes = nodes.filter((node) => selectedIds.has(node.id));
  const internalEdges: Edge[] = [];
  const incomingBoundaryEdges: Edge[] = [];
  const outgoingBoundaryEdges: Edge[] = [];
  edges.forEach((edge) => {
    const sourceIn = selectedIds.has(edge.source);
    const targetIn = selectedIds.has(edge.target);
    if (sourceIn && targetIn) internalEdges.push(edge);
    else if (targetIn) incomingBoundaryEdges.push(edge);
    else if (sourceIn) outgoingBoundaryEdges.push(edge);
  });

  if (incomingBoundaryEdges.length === 0) {
    return { internalNodes, internalEdges, incomingBoundaryEdges, outgoingBoundaryEdges, error: 'Selection is not connected to the rest of the chain.' };
  }
  if (incomingBoundaryEdges.length > 1) {
    return {
      internalNodes, internalEdges, incomingBoundaryEdges, outgoingBoundaryEdges,
      error: 'Preprocessing chains are linear - a selection can only have one entry point.',
    };
  }
  const exitSources = new Set(outgoingBoundaryEdges.map((edge) => edge.source));
  if (exitSources.size > 1) {
    return {
      internalNodes, internalEdges, incomingBoundaryEdges, outgoingBoundaryEdges,
      error: 'Selection has more than one exit point.',
    };
  }

  return { internalNodes, internalEdges, incomingBoundaryEdges, outgoingBoundaryEdges, error: null };
}

export function buildPreprocessingGroupSubgraph(
  internalNodes: Node<BlockNodeData>[],
  internalEdges: Edge[],
  incomingBoundaryEdges: Edge[],
): { nodes: Node<BlockNodeData>[]; edges: Edge[] } {
  const start = makeStartNode();
  const nodes = [start, ...internalNodes];
  const syntheticEntryEdges: Edge[] = incomingBoundaryEdges.map((edge, index) => ({
    id: `e-${START_NODE_ID}-${edge.target}-${index}`,
    source: START_NODE_ID,
    target: edge.target,
  }));
  const edges = [...internalEdges, ...syntheticEntryEdges];
  return { nodes, edges };
}

// ── Serialization (edges are fully generic - reuse the Model Editor's) ────

export function serializePreprocessingNodes(nodes: Node<BlockNodeData>[]): Record<string, unknown>[] {
  return nodes.map((node) => ({
    id: node.id,
    type: node.type,
    position: node.position,
    blockType: node.data.block.type,
    params: node.data.block.params,
  }));
}

export function deserializePreprocessingNodes(raw: Record<string, unknown>[], onDelete: (id: string) => void): Node<BlockNodeData>[] {
  return raw.map((entry) => {
    const id = String(entry.id);
    const rawType = entry.type;
    const nodeType = rawType === 'start' || isPipelineAnchor(String(rawType)) || rawType === GROUP_NODE_TYPE ? String(rawType) : 'block';
    const position = entry.position as { x: number; y: number };
    const blockType = String(entry.blockType ?? 'BandpassFilter');
    const params = (entry.params as Record<string, unknown> | undefined) ?? {};
    return { id, type: nodeType, position, data: { block: { id, type: blockType, params }, onDelete } };
  });
}

export function makeStepNode(
  type: string,
  params: Record<string, unknown>,
  position: { x: number; y: number },
  onDelete: (id: string) => void,
): Node<BlockNodeData> {
  const id = makeId('step');
  return { id, type: 'block', position, data: { block: { id, type, params }, onDelete } };
}
