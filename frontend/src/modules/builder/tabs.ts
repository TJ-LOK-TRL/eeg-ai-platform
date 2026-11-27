import type { Edge, Node } from 'reactflow';

import type { FragmentContext } from '../../shared/api/fragment';
import { blockSpecsToCompiled, compiledToGraph, makeStartNode } from '../fragment-builder/graph';
import { makeId } from '../fragment-builder/ids';
import type { BlockNodeData, BlockShape } from '../fragment-builder/types';
import { fragmentYamlText } from '../fragment-builder/yamlSync';
import { makePipelineAnchors } from '../preprocessing/graph';

export type TraceStatus = 'idle' | 'computing' | 'done' | 'error';
export type BuilderTabKind = 'fragment' | 'preprocessing' | 'experiment';

interface BaseTab {
  id: string;
  name: string;
  savedModelId: number | null;
  dirty: boolean;
  yamlDraft: string;
}

export interface FragmentBuilderTab extends BaseTab {
  kind: 'fragment';
  nodes: Node<BlockNodeData>[];
  edges: Edge[];
  context: FragmentContext;
  shapeById: Record<string, BlockShape>;
  traceStatus: TraceStatus;
  traceMessage: string;
  // Full error text (Python traceback when available) behind the short
  // one-line traceMessage shown in the toolbar - kept per-tab so it's still
  // there if you switch away and back without re-triggering the trace.
  traceDetails: string;
  // Which Fold groups (see BlockNodeData.foldId) currently render as one
  // collapsed box rather than all their member nodes - pure view state,
  // never touches nodes/edges or compilation (see computeDisplayGraph).
  collapsedFoldIds: Set<string>;
}

export interface PreprocessingBuilderTab extends BaseTab {
  kind: 'preprocessing';
  nodes: Node<BlockNodeData>[];
  edges: Edge[];
}

// The run an experiment tab was opened from (History): the YAML that run ran,
// and whether the tab compiled to something else when it was opened (one of
// its linked saved models has changed since the run).
export interface RunOrigin {
  runId: number;
  yamlText: string;
  differs: boolean;
}

export interface ExperimentBuilderTab extends BaseTab {
  kind: 'experiment';
  nodes: Node[];
  edges: Edge[];
  // Last error from the live compile preview (missing dataset, disconnected
  // model, etc.) - shown in the toolbar so a broken config is visible before
  // Train is even clicked, not just as a training-time failure.
  compileError: string;
  fromRun?: RunOrigin;
}

// One canvas, tabs of 3 kinds - each kind still owns its real node/edge
// shape, compiler, palette and save payload (see fragment-builder/,
// preprocessing/, experiment/); this union is only the "which kind is this
// tab, and what does every kind have in common" layer that used to be 3
// near-identical page components.
export type BuilderTab = FragmentBuilderTab | PreprocessingBuilderTab | ExperimentBuilderTab;

export const DEFAULT_CONTEXT: FragmentContext = {
  n_channels: 22,
  n_times: 256,
  n_classes: 4,
  sfreq: 250,
};

export function makeBuilderTabId(): string {
  return makeId('tab');
}

export function makeBlankFragmentTab(name: string, onDelete: (id: string) => void): FragmentBuilderTab {
  const compiled = blockSpecsToCompiled([]);
  const { nodes, edges } = compiledToGraph(compiled, onDelete);
  return {
    kind: 'fragment',
    id: makeBuilderTabId(),
    name,
    savedModelId: null,
    dirty: false,
    nodes,
    edges,
    context: DEFAULT_CONTEXT,
    yamlDraft: fragmentYamlText(compiled),
    shapeById: {},
    traceStatus: 'idle',
    traceMessage: '',
    traceDetails: '',
    collapsedFoldIds: new Set(),
  };
}

export function makeBlankPreprocessingTab(name: string): PreprocessingBuilderTab {
  return {
    kind: 'preprocessing',
    id: makeBuilderTabId(),
    name,
    savedModelId: null,
    dirty: false,
    nodes: makePipelineAnchors(),
    edges: [],
    yamlDraft: '',
  };
}

export function makeBlankExperimentTab(name: string): ExperimentBuilderTab {
  const start = makeStartNode();
  start.position = { x: -420, y: 0 };
  return {
    kind: 'experiment',
    id: makeBuilderTabId(),
    name,
    savedModelId: null,
    dirty: false,
    nodes: [start],
    edges: [],
    yamlDraft: '',
    compileError: '',
  };
}

export function makeBlankTabForKind(kind: BuilderTabKind, name: string, onDelete: (id: string) => void): BuilderTab {
  switch (kind) {
    case 'fragment':
      return makeBlankFragmentTab(name, onDelete);
    case 'preprocessing':
      return makeBlankPreprocessingTab(name);
    case 'experiment':
      return makeBlankExperimentTab(name);
  }
}

export const TAB_KIND_LABEL: Record<BuilderTabKind, string> = {
  fragment: 'Model',
  preprocessing: 'Preprocessing',
  experiment: 'Experiment',
};
