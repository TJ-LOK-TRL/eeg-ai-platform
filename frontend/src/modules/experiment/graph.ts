import type { Edge, Node } from 'reactflow';

import { GROUP_NODE_TYPE, makeGroupNode, makeStartNode, START_NODE_ID } from '../fragment-builder/graph';
import { makeId } from '../fragment-builder/ids';
import type { BlockNodeData } from '../fragment-builder/types';
import type { ClassicalParts } from './classicalModel';
import { isAllowedClassicalInput, isCatalogRefKind, isClassicalKind, type CatalogRefKind, type CatalogRefNodeData, type CatalogRefSpec } from './types';

// A node "counts" as active in the compiled YAML only if it's connected to
// the Start node, through edges drawn either way: the canvas shows no arrow,
// and which way an edge runs is only which of its two nodes the drag started
// from (EEGNet's bottom handle to Preprocessing's top one gives EEGNet ->
// Preprocessing). Where the direction does mean something - the order of an
// architecture's blocks, the Encoder -> Steps -> Classifier path - the
// compiler reads it from the edges themselves, not from here. This is what
// lets you park a second, fully-configured candidate block next to the live
// one without deleting/re-entering its params: leave it disconnected and
// it's simply excluded, no error.
export function reachableFromStart(nodes: Node[], edges: Edge[]): Set<string> {
  const nodeIds = new Set(nodes.map((node) => node.id));
  const outgoing = new Map<string, string[]>();
  edges.forEach((edge) => {
    outgoing.set(edge.source, [...(outgoing.get(edge.source) ?? []), edge.target]);
    outgoing.set(edge.target, [...(outgoing.get(edge.target) ?? []), edge.source]);
  });
  const seen = new Set<string>();
  const queue: string[] = [START_NODE_ID];
  while (queue.length > 0) {
    const current = queue.shift() as string;
    if (seen.has(current)) continue;
    seen.add(current);
    for (const next of outgoing.get(current) ?? []) {
      if (!seen.has(next) && nodeIds.has(next)) queue.push(next);
    }
  }
  seen.delete(START_NODE_ID);
  return seen;
}

// A hub configures the run (data, evaluation, training) instead of being
// part of the model's data flow - it's active just by being reachable.
export function isHubNode(node: Node): boolean {
  return (
    node.type === 'dataset' || node.type === 'epoching' || node.type === 'evaluator' || node.type === 'trainer' || node.type === PREPROCESSING_REF_NODE_TYPE
  );
}

// A block of a neural architecture: anything that is neither Start, a hub,
// nor part of a classical model.
export function isArchNode(node: Node): boolean {
  return node.type !== 'start' && !isHubNode(node) && !isClassicalKind(node.type);
}

// Whether the canvas accepts a new edge: one ending on a classical part must
// come from what that part reads (see isAllowedClassicalInput).
export function isAllowedExperimentEdge(sourceId: string | null, targetId: string | null, nodes: Node[]): boolean {
  const target = nodes.find((node) => node.id === targetId);
  if (!target || !isClassicalKind(target.type)) return true;
  return isAllowedClassicalInput(nodes.find((node) => node.id === sourceId)?.type, target.type);
}

// The live classical model, in pipeline order: the encoder, then the steps
// along the edges from it, then the classifier they lead to. Every live
// classical node must be on that path.
export function classicalChain(nodes: Node[], edges: Edge[], reachable: Set<string>): ClassicalParts<CatalogRefSpec> | { error: string } {
  const live = nodes.filter((node): node is Node<CatalogRefNodeData> => isClassicalKind(node.type) && reachable.has(node.id));
  const ofKind = (kind: string): Node<CatalogRefNodeData>[] => live.filter((node) => node.type === kind);
  const [encoder, classifier] = [ofKind('encoder'), ofKind('classifier')];
  if (encoder.length !== 1 || classifier.length !== 1) {
    return { error: 'A classical model needs exactly one Encoder and one Classifier.' };
  }
  const byId = new Map(live.map((node) => [node.id, node]));
  const steps: Node<CatalogRefNodeData>[] = [];
  let current = encoder[0];
  while (current.type !== 'classifier') {
    const nexts = edges.filter((edge) => edge.source === current.id && byId.has(edge.target)).map((edge) => byId.get(edge.target) as Node<CatalogRefNodeData>);
    if (nexts.length !== 1 || steps.includes(nexts[0])) {
      return { error: 'The classical model must be one path: Encoder, then its Steps in order, then the Classifier.' };
    }
    current = nexts[0];
    if (current.type === 'step') steps.push(current);
  }
  if (steps.length !== ofKind('step').length) {
    return { error: 'Every connected Step must be on the path from the Encoder to the Classifier.' };
  }
  return { encoder: encoder[0].data.ref, steps: steps.map((node) => node.data.ref), classifier: classifier[0].data.ref };
}

// Experiments saved before Start existed here have every hub node always
// active, and every model node (arch block or classical part) with no
// incoming model edge acting as an implicit root - inserting a Start wired
// to exactly that same set reproduces the old "everything present compiles"
// behavior exactly, so nothing silently breaks on first load. The same rule
// wires a graph parsed from YAML text.
export function ensureStartNode(nodes: Node[], edges: Edge[]): { nodes: Node[]; edges: Edge[] } {
  if (nodes.some((node) => node.id === START_NODE_ID)) return { nodes, edges };

  const hubIds = new Set(nodes.filter(isHubNode).map((node) => node.id));
  const modelIncoming = new Set(edges.filter((edge) => !hubIds.has(edge.source) && !hubIds.has(edge.target)).map((edge) => edge.target));
  const startTargets = nodes.filter((node) => hubIds.has(node.id) || !modelIncoming.has(node.id));

  const start = makeStartNode();
  start.position = { x: -420, y: 0 };
  const newEdges = [...edges, ...startTargets.map((node) => ({ id: `start-${node.id}`, source: START_NODE_ID, target: node.id }))];
  return { nodes: [start, ...nodes], edges: newEdges };
}

// A reference to a complete preprocessing pipeline (built and saved in its
// own Preprocessing canvas) - visually identical to a fragment Group
// reference (same GroupNode component), but a distinct node type so
// double-click can route to the right page.
export const PREPROCESSING_REF_NODE_TYPE = 'preprocessingRef';

export function makeCatalogRefNode(
  kind: CatalogRefKind,
  spec: Omit<CatalogRefSpec, 'id'>,
  position: { x: number; y: number },
  onDelete: (id: string) => void,
): Node<CatalogRefNodeData> {
  const id = makeId(kind);
  return { id, type: kind, position, data: { kind, ref: { id, ...spec }, onDelete } };
}

export function makePreprocessingRefNode(
  savedModelId: number,
  name: string,
  position: { x: number; y: number },
  onDelete: (id: string) => void,
): Node<BlockNodeData> {
  return { ...makeGroupNode(savedModelId, name, position, onDelete), type: PREPROCESSING_REF_NODE_TYPE };
}

// Same shape as the Model Editor's serializeNodes/deserializeNodes, plus the
// Experiment-only catalog-ref node types - kept separate rather
// than extending the fragment module's version since CatalogRefNodeData
// doesn't share a common structure with BlockNodeData to serialize
// generically.
export function serializeExperimentNodes(nodes: Node[]): Record<string, unknown>[] {
  return nodes.map((node) => {
    if (isCatalogRefKind(node.type)) {
      const data = node.data as CatalogRefNodeData;
      return { id: node.id, type: node.type, position: node.position, ref: data.ref };
    }
    const data = node.data as BlockNodeData;
    return { id: node.id, type: node.type, position: node.position, blockType: data.block.type, params: data.block.params };
  });
}

export function deserializeExperimentNodes(raw: Record<string, unknown>[], onDelete: (id: string) => void): Node[] {
  return raw.map((entry) => {
    const id = String(entry.id);
    const position = entry.position as { x: number; y: number };
    if (typeof entry.type === 'string' && isCatalogRefKind(entry.type)) {
      const kind: CatalogRefKind = entry.type;
      const ref = entry.ref as CatalogRefSpec;
      return { id, type: kind, position, data: { kind, ref: { ...ref, id }, onDelete } };
    }
    const rawType = entry.type;
    const nodeType =
      rawType === 'start' || rawType === 'merge' || rawType === 'end' || rawType === GROUP_NODE_TYPE || rawType === PREPROCESSING_REF_NODE_TYPE
        ? rawType
        : 'block';
    const blockType = String(entry.blockType ?? 'LayerBlock');
    const params = (entry.params as Record<string, unknown> | undefined) ?? {};
    return { id, type: nodeType, position, data: { block: { id, type: blockType, params }, onDelete } };
  });
}

export function serializeExperimentEdges(edges: Edge[]): Record<string, unknown>[] {
  return edges.map((edge) => ({ id: edge.id, source: edge.source, target: edge.target }));
}

export function deserializeExperimentEdges(raw: Record<string, unknown>[]): Edge[] {
  return raw.map((entry) => ({ id: String(entry.id), source: String(entry.source), target: String(entry.target) }));
}

// What makes two nodes "the same" across a YAML re-parse: their kind and
// class (or block type), not their id - the parse always mints fresh ids.
function layoutKey(node: Node): string {
  if (isCatalogRefKind(node.type)) return `${node.type}:${(node.data as CatalogRefNodeData).ref.className}`;
  if (node.type === 'start') return 'start';
  return `${node.type}:${(node.data as BlockNodeData).block.type}`;
}

// Applying the YAML panel rebuilds the experiment graph from the text. This
// puts back what the text can't carry: a node that is still there stays
// where the user placed it (matched in order by kind and class), and the
// parts the YAML doesn't describe are kept as they were - the linked
// preprocessing pipeline (the YAML only holds its steps) and every parked,
// unconnected candidate.
export function mergeParsedExperimentGraph(previous: { nodes: Node[]; edges: Edge[] }, parsed: { nodes: Node[]; edges: Edge[] }): { nodes: Node[]; edges: Edge[] } {
  const reachable = reachableFromStart(previous.nodes, previous.edges);
  const live = previous.nodes.filter((node) => node.id === START_NODE_ID || reachable.has(node.id));
  const queues = new Map<string, Node[]>();
  for (const node of live) queues.set(layoutKey(node), [...(queues.get(layoutKey(node)) ?? []), node]);
  const placed = parsed.nodes.map((node) => {
    const match = queues.get(layoutKey(node))?.shift();
    return match ? { ...node, position: match.position } : node;
  });

  const isParked = (node: Node): boolean => node.id !== START_NODE_ID && !reachable.has(node.id);
  const isLivePipeline = (node: Node): boolean => node.type === PREPROCESSING_REF_NODE_TYPE && reachable.has(node.id);
  const kept = previous.nodes.filter((node) => isParked(node) || isLivePipeline(node));
  const keptIds = new Set(kept.map((node) => node.id));
  const keptEdges = previous.edges.filter(
    (edge) => keptIds.has(edge.target) && (keptIds.has(edge.source) || edge.source === START_NODE_ID),
  );
  // A kept pipeline that hung off a node the parse replaced stays active.
  const fed = new Set(keptEdges.map((edge) => edge.target));
  const reattached = kept
    .filter((node) => reachable.has(node.id) && !fed.has(node.id))
    .map((node) => ({ id: `start-${node.id}`, source: START_NODE_ID, target: node.id }));

  return { nodes: [...placed, ...kept], edges: [...parsed.edges, ...keptEdges, ...reattached] };
}
