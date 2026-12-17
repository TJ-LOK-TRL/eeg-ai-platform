import type { Edge, Node } from 'reactflow';

import { GROUP_NODE_TYPE, makeGroupNode, makeStartNode, SLOT_WIDTH, START_NODE_ID } from '../fragment-builder/graph';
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
// behavior exactly, so nothing silently breaks on first load. A graph read
// from YAML text is drawn as a chain instead (see chainFromStart).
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

// One part of an experiment in a chain: its nodes and their own edges, and
// where the chain comes in and goes out (a model comes in at its first
// blocks and goes out from its last; a single node is both).
export interface ChainPart {
  nodes: Node[];
  edges: Edge[];
  entries: string[];
  exits: string[];
}

export function singleNodePart(node: Node): ChainPart {
  return { nodes: [node], edges: [], entries: [node.id], exits: [node.id] };
}

// A graph read from YAML text, drawn as one row from a new Start, the parts
// in the caller's order (the order the experiment runs: dataset, epoching,
// pipeline, model, trainer, evaluation), each wired to the next. All of it
// is then reachable from Start, so active, as everything written in the
// text is meant to be.
export function chainFromStart(parts: ChainPart[]): { nodes: Node[]; edges: Edge[] } {
  const nodes: Node[] = [makeStartNode()];
  const edges: Edge[] = [];
  let exits = [START_NODE_ID];
  let x = SLOT_WIDTH;
  for (const part of parts) {
    if (part.nodes.length === 0) continue;
    const xs = part.nodes.map((node) => node.position.x);
    const left = Math.min(...xs);
    nodes.push(...part.nodes.map((node) => ({ ...node, position: { x: node.position.x - left + x, y: node.position.y } })));
    edges.push(...part.edges);
    for (const source of exits) {
      for (const target of part.entries) edges.push({ id: `e-${source}-${target}`, source, target });
    }
    exits = part.exits;
    x += Math.max(...xs) - left + SLOT_WIDTH;
  }
  return { nodes, edges };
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

// Whether the parsed graph is the live one again: every node matched to one
// of the live nodes, and the same edges between them.
function sameWiring(live: Node[], previousEdges: Edge[], parsed: { nodes: Node[]; edges: Edge[] }, matches: (Node | undefined)[]): boolean {
  if (matches.some((match) => match === undefined) || parsed.nodes.length !== live.length) return false;
  const liveIds = new Set(live.map((node) => node.id));
  const before = new Set(
    previousEdges.filter((edge) => liveIds.has(edge.source) && liveIds.has(edge.target)).map((edge) => `${edge.source}>${edge.target}`),
  );
  const matchedId = new Map(parsed.nodes.map((node, index) => [node.id, (matches[index] as Node).id]));
  const after = new Set(parsed.edges.map((edge) => `${matchedId.get(edge.source)}>${matchedId.get(edge.target)}`));
  return before.size === after.size && [...after].every((edge) => before.has(edge));
}

// Applying the YAML panel rebuilds the experiment graph from the text, which
// now carries all of the live graph (the pipeline too: see
// parsePipelineSteps in yamlSync.ts). Where the nodes go: when the text
// describes the same nodes wired the same way (only values changed), each
// stays where the user placed it (matched in order by kind and class);
// otherwise the text's own drawing is used, a row from where the user's
// Start is. Parked, unconnected candidates are not in the text and
// are kept as they were.
export function mergeParsedExperimentGraph(previous: { nodes: Node[]; edges: Edge[] }, parsed: { nodes: Node[]; edges: Edge[] }): { nodes: Node[]; edges: Edge[] } {
  const reachable = reachableFromStart(previous.nodes, previous.edges);
  const live = previous.nodes.filter((node) => node.id === START_NODE_ID || reachable.has(node.id));
  const queues = new Map<string, Node[]>();
  for (const node of live) queues.set(layoutKey(node), [...(queues.get(layoutKey(node)) ?? []), node]);
  const matches = parsed.nodes.map((node) => queues.get(layoutKey(node))?.shift());

  let placed: Node[];
  if (sameWiring(live, previous.edges, parsed, matches)) {
    placed = parsed.nodes.map((node, index) => ({ ...node, position: (matches[index] as Node).position }));
  } else {
    const previousStart = live.find((node) => node.id === START_NODE_ID);
    const parsedStart = parsed.nodes.find((node) => node.id === START_NODE_ID);
    const dx = previousStart && parsedStart ? previousStart.position.x - parsedStart.position.x : 0;
    const dy = previousStart && parsedStart ? previousStart.position.y - parsedStart.position.y : 0;
    placed = parsed.nodes.map((node) => ({ ...node, position: { x: node.position.x + dx, y: node.position.y + dy } }));
  }

  const parked = previous.nodes.filter((node) => node.id !== START_NODE_ID && !reachable.has(node.id));
  const parkedIds = new Set(parked.map((node) => node.id));
  const parkedEdges = previous.edges.filter((edge) => parkedIds.has(edge.source) && parkedIds.has(edge.target));
  return { nodes: [...placed, ...parked], edges: [...parsed.edges, ...parkedEdges] };
}
