import { collectFoldGroups, deserializeEdges, deserializeNodes, serializeEdges, serializeNodes } from '../fragment-builder/graph';
import {
  deserializeExperimentEdges,
  deserializeExperimentNodes,
  ensureStartNode,
  serializeExperimentEdges,
  serializeExperimentNodes,
} from '../experiment/graph';
import { deserializePreprocessingNodes, serializePreprocessingNodes } from '../preprocessing/graph';
import { DEFAULT_CONTEXT, type BuilderTab, type BuilderTabKind } from './tabs';
import type { FragmentContext } from '../../shared/api/fragment';
import { readUserStorage, writeUserStorage } from '../../shared/userStorage';

// v2: nodes hold the engine's raw specs (a torch layer's layer_cls, the
// TrainerConfig node, classical steps). A v1 session's open tabs are not
// carried over: saved models were migrated in the database, unsaved edits
// in v1 tabs are dropped.
// v3: experiments cut their trials with an Epoching node, pipelines have Recordings/Trials/Split.
const STORAGE_KEY = 'eeg-site:builder-session-v3';
const OLD_KEYS: Record<BuilderTabKind, string> = {
  fragment: 'eeg-site:fragment-builder-session',
  preprocessing: 'eeg-site:preprocessing-session',
  experiment: 'eeg-site:experiment-session',
};

interface StoredTab {
  kind: BuilderTabKind;
  id: string;
  name: string;
  savedModelId: number | null;
  dirty: boolean;
  nodes: Record<string, unknown>[];
  edges: Record<string, unknown>[];
  context?: FragmentContext;
  // Fragment tabs only - which Fold groups were shown collapsed.
  collapsedFoldIds?: string[];
}

interface StoredSession {
  activeTabId: string;
  tabs: StoredTab[];
}

export function saveBuilderSession(userId: number, tabs: BuilderTab[], activeTabId: string): void {
  try {
    const stored: StoredSession = {
      activeTabId,
      tabs: tabs.map((tab): StoredTab => {
        if (tab.kind === 'fragment') {
          return {
            kind: 'fragment',
            id: tab.id,
            name: tab.name,
            savedModelId: tab.savedModelId,
            dirty: tab.dirty,
            nodes: serializeNodes(tab.nodes),
            edges: serializeEdges(tab.edges),
            context: tab.context,
            collapsedFoldIds: [...tab.collapsedFoldIds],
          };
        }
        if (tab.kind === 'preprocessing') {
          return {
            kind: 'preprocessing',
            id: tab.id,
            name: tab.name,
            savedModelId: tab.savedModelId,
            dirty: tab.dirty,
            nodes: serializePreprocessingNodes(tab.nodes),
            edges: serializeEdges(tab.edges),
          };
        }
        return {
          kind: 'experiment',
          id: tab.id,
          name: tab.name,
          savedModelId: tab.savedModelId,
          dirty: tab.dirty,
          nodes: serializeExperimentNodes(tab.nodes),
          edges: serializeExperimentEdges(tab.edges),
        };
      }),
    };
    writeUserStorage(STORAGE_KEY, userId, JSON.stringify(stored));
  } catch {
    // Quota exceeded, private browsing, etc. - restoring open tabs is a
    // nicety, never worth surfacing an error for.
  }
}

function tabFromStored(tab: StoredTab, onDelete: (id: string) => void): BuilderTab {
  if (tab.kind === 'fragment') {
    const nodes = deserializeNodes(tab.nodes, onDelete);
    return {
      kind: 'fragment',
      id: tab.id,
      name: tab.name,
      savedModelId: tab.savedModelId,
      dirty: tab.dirty,
      nodes,
      edges: deserializeEdges(tab.edges),
      context: tab.context ?? DEFAULT_CONTEXT,
      // Recomputed by the YAML-mirror / shape-trace effects shortly after mount.
      yamlDraft: '',
      shapeById: {},
      traceStatus: 'idle',
      traceMessage: '',
      traceDetails: '',
      // Sessions saved before this field existed fall back to "every fold
      // starts collapsed", same as freshly opening a saved model.
      collapsedFoldIds: new Set(tab.collapsedFoldIds ?? collectFoldGroups(nodes).map((group) => group.foldId)),
    };
  }
  if (tab.kind === 'preprocessing') {
    return {
      kind: 'preprocessing',
      id: tab.id,
      name: tab.name,
      savedModelId: tab.savedModelId,
      dirty: tab.dirty,
      nodes: deserializePreprocessingNodes(tab.nodes, onDelete),
      edges: deserializeEdges(tab.edges),
      yamlDraft: '',
    };
  }
  // A session saved before Start existed here has no such node - insert one
  // wired to everything already present so nothing that used to compile
  // silently stops the moment the session is restored.
  const { nodes: experimentNodes, edges: experimentEdges } = ensureStartNode(
    deserializeExperimentNodes(tab.nodes, onDelete),
    deserializeExperimentEdges(tab.edges),
  );
  return {
    kind: 'experiment',
    id: tab.id,
    name: tab.name,
    savedModelId: tab.savedModelId,
    dirty: tab.dirty,
    nodes: experimentNodes,
    edges: experimentEdges,
    yamlDraft: '',
    compileError: '',
  };
}

// One-time migration for anyone with in-progress work under the old
// per-page session keys (from when this was 3 separate canvases) - merges
// all three into the unified session on first load under the new key, then
// clears the old keys so this only ever runs once.
function migrateOldSessions(): StoredSession | null {
  const tabs: StoredTab[] = [];
  let activeTabId = '';
  for (const kind of ['experiment', 'fragment', 'preprocessing'] as BuilderTabKind[]) {
    const raw = localStorage.getItem(OLD_KEYS[kind]);
    if (!raw) continue;
    try {
      const parsed = JSON.parse(raw) as { activeTabId: string; tabs: Omit<StoredTab, 'kind'>[] };
      if (Array.isArray(parsed.tabs)) {
        tabs.push(...parsed.tabs.map((tab) => ({ ...tab, kind })));
        if (parsed.tabs.some((tab) => tab.id === parsed.activeTabId)) activeTabId = parsed.activeTabId;
      }
    } catch {
      // Skip a corrupt old session rather than fail the whole migration.
    }
    localStorage.removeItem(OLD_KEYS[kind]);
  }
  if (tabs.length === 0) return null;
  return { activeTabId: activeTabId || tabs[0].id, tabs };
}

export function loadBuilderSession(userId: number, onDelete: (id: string) => void): { tabs: BuilderTab[]; activeTabId: string } | null {
  try {
    const raw = readUserStorage(STORAGE_KEY, userId);
    const stored: StoredSession | null = raw ? (JSON.parse(raw) as StoredSession) : migrateOldSessions();
    if (!stored || !Array.isArray(stored.tabs) || stored.tabs.length === 0) return null;

    const tabs = stored.tabs.map((tab) => tabFromStored(tab, onDelete));
    const activeTabId = tabs.some((tab) => tab.id === stored.activeTabId) ? stored.activeTabId : tabs[0].id;
    return { tabs, activeTabId };
  } catch {
    return null;
  }
}
