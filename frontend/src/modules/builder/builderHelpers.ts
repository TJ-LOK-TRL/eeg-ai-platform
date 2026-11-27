import type { Edge, Node } from 'reactflow';

import type { BlockCatalog, CatalogParam } from '../../shared/api/fragment';
import type { PreprocessingCatalog } from '../../shared/api/preprocessing';
import type { ExperimentDragPayload } from '../experiment/ExperimentPalette';
import { isArchNode, reachableFromStart } from '../experiment/graph';
import type { ClassicalKind } from '../experiment/types';
import { START_NODE_ID } from '../fragment-builder/graph';
import type { PaletteDragPayload } from '../fragment-builder/Palette';
import type { FragmentBlockSpec } from '../fragment-builder/types';
import type { PreprocessingDragPayload } from '../preprocessing/Palette';
import { DEFAULT_CONTEXT } from './tabs';

// The engine resolves '$name' params against exactly these 4 keys (see
// FragmentContext / ObjectBuilder in the engine) - derived from
// DEFAULT_CONTEXT rather than hardcoded so the two can't drift apart.
export const CONTEXT_VARIABLE_NAMES: string[] = Object.keys(DEFAULT_CONTEXT);

export type AnyDragPayload = PaletteDragPayload | PreprocessingDragPayload | ExperimentDragPayload;

export type ExperimentBucket = 'dataset' | 'epoching' | 'evaluator' | 'trainer' | 'preprocessingRef' | 'arch' | ClassicalKind;

// Whether some node of the given kind is already reachable from Start - used
// to decide whether a freshly dropped node of that kind should auto-connect
// (nothing of its kind live yet) or drop in disconnected (one's already
// active, so the new one is a parked candidate instead).
export function isExperimentBucketActive(bucket: ExperimentBucket, nodes: Node[], edges: Edge[]): boolean {
  const reachable = reachableFromStart(nodes, edges);
  if (bucket === 'arch') return nodes.some((node) => isArchNode(node) && reachable.has(node.id));
  return nodes.some((node) => node.type === bucket && reachable.has(node.id));
}

// Wires a just-dropped classical part into the live classical model: the
// encoder hangs from Start, a step goes last among the steps (right before
// the classifier, taking its incoming edge's place), the classifier after
// the last step or else the encoder. An encoder or classifier whose slot is
// taken, or a part with nothing live to attach to, drops in unconnected, a
// parked candidate. Returns the new edges.
export function wireClassicalPart(kind: ClassicalKind, nodeId: string, nodes: Node[], edges: Edge[]): Edge[] {
  const reachable = reachableFromStart(nodes, edges);
  const live = (part: ClassicalKind): Node[] => nodes.filter((node) => node.type === part && reachable.has(node.id));
  const edge = (source: string, target: string): Edge => ({ id: `${source}-${target}`, source, target });
  const [encoder] = live('encoder');
  const [classifier] = live('classifier');
  // The end of the encoder -> steps run.
  let last: Node | undefined = encoder;
  const seen = new Set<string>();
  while (last && !seen.has(last.id)) {
    seen.add(last.id);
    const from: string = last.id;
    const next = live('step').find((step) => edges.some((e) => e.source === from && e.target === step.id));
    if (!next) break;
    last = next;
  }

  if (kind === 'encoder') return encoder ? edges : [...edges, edge(START_NODE_ID, nodeId)];
  if (kind === 'classifier') return classifier || !last ? edges : [...edges, edge(last.id, nodeId)];
  if (!last) return edges;
  const intoClassifier = classifier ? edges.find((e) => e.source === last.id && e.target === classifier.id) : undefined;
  const rewired = intoClassifier && classifier ? [...edges.filter((e) => e !== intoClassifier), edge(nodeId, classifier.id)] : edges;
  return [...rewired, edge(last.id, nodeId)];
}

export function findBlockCatalogParams(
  kind: 'fragment' | 'preprocessing',
  block: FragmentBlockSpec,
  fragmentCatalog: BlockCatalog | null,
  preprocessingCatalog: PreprocessingCatalog | null,
): CatalogParam[] | undefined {
  if (kind === 'fragment') {
    if (block.type === 'LayerBlock') {
      // Every torch layer shares the same generic 'LayerBlock' type - the
      // actual layer class lives in params.layer_cls ('<Conv1d>'), which
      // is what the catalog's torch_layers entries are fixed on too.
      // Matching on `type` alone (as fragment_blocks do) would always hit
      // whichever torch layer happens to sort first.
      const layerCls = block.params.layer_cls;
      return fragmentCatalog?.torch_layers.find((candidate) => candidate.fixed.layer_cls === layerCls)?.params;
    }
    const entry = fragmentCatalog?.fragment_blocks.find((candidate) => candidate.type === block.type);
    return entry?.params;
  }
  const entry = [
    ...(preprocessingCatalog?.recording_steps ?? []),
    ...(preprocessingCatalog?.preprocessors ?? []),
    ...(preprocessingCatalog?.augmentations ?? []),
  ].find((candidate) => candidate.type === block.type);
  return entry?.params;
}
