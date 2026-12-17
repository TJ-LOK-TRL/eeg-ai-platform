import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  addEdge,
  applyEdgeChanges,
  applyNodeChanges,
  type Connection,
  type Edge,
  type Node,
  type OnConnect,
  type OnEdgesChange,
  type OnNodesChange,
} from 'reactflow';
import 'reactflow/dist/style.css';
import { useSearchParams } from 'react-router-dom';

import { computeAutoLayout, layoutStrandedAside, reachableIds, type AutoLayoutOrientation } from '../../shared/autoLayout';
import { computeRoutedEdges } from '../../shared/edgeRouting';
import { centerNodesByMeasuredSize } from '../../shared/layoutSpacing';
import { ROUTED_EDGE_TYPE } from '../../shared/RoutedEdge';
import { GraphCanvas } from '../../shared/components/GraphCanvas';
import type { NestedCatalogEntry } from '../../shared/components/ParamsEditor';
import { SelectionContextMenu } from '../../shared/components/SelectionContextMenu';
import { TabBar } from '../../shared/components/TabBar';
import { TextModal } from '../../shared/components/TextModal';
import { YamlPanel } from '../../shared/components/YamlPanel';
import { useCurrentUser } from '../../shared/auth/authContext';
import { isNotFoundError } from '../../shared/api/client';
import { datasetParamChoices } from '../../shared/api/dataset';
import { getExperimentModel } from '../../shared/api/experiment';
import type { CatalogParam, FragmentContext, ModelSummary } from '../../shared/api/fragment';
import { createModel, getModel } from '../../shared/api/fragment';
import { createPreprocessingModel, getPreprocessingModel, type PreprocessingModelSummary } from '../../shared/api/preprocessing';
import type { RunConfig } from '../../shared/api/runs';
import { hasErrors, issueTargets } from '../../shared/configIssues';
import { buildDefaultParams } from '../../shared/paramSeed';
import { BlockEditPanel } from '../fragment-builder/BlockEditPanel';
import { ModelOptionsPanel } from '../fragment-builder/ModelOptionsPanel';
import {
  buildGroupSubgraph,
  cloneGraph,
  collectFoldGroups,
  compileGraphAsync,
  computeCompiledAutoLayout,
  computeDisplayGraph,
  deserializeEdges,
  deserializeNodes,
  finishFoldSelection,
  FOLD_NODE_TYPE,
  GROUP_NODE_TYPE,
  makeBlockNode,
  makeEndNode,
  makeGroupNode,
  makeMergeNode,
  modelOptionsOf,
  positionEndNode,
  prepareGroupSelection,
  serializeEdges,
  serializeNodes,
  START_NODE_ID,
  ungroupFold,
} from '../fragment-builder/graph';
import { PALETTE_DRAG_MIME, type PaletteDragPayload } from '../fragment-builder/Palette';
import type { BlockNodeData, FragmentBlockSpec } from '../fragment-builder/types';
import { fragmentYamlText } from '../fragment-builder/yamlSync';

import { CatalogRefInfoPanel } from '../experiment/CatalogRefInfoPanel';
import type { LocatedExperimentIssue } from '../experiment/configIssues';
import { DatasetFacts } from '../experiment/DatasetFacts';
import { EXPERIMENT_DRAG_MIME, type ExperimentDragPayload } from '../experiment/ExperimentPalette';
import {
  deserializeExperimentEdges,
  deserializeExperimentNodes,
  ensureStartNode,
  isAllowedExperimentEdge,
  makeCatalogRefNode,
  makePreprocessingRefNode,
  PREPROCESSING_REF_NODE_TYPE,
} from '../experiment/graph';
import { TrainingProgressPopup } from '../experiment/TrainingProgressPopup';
import { isSearchableKind } from '../experiment/classicalSearch';
import { isCatalogRefKind, type CatalogRefNodeData, type ClassicalKind } from '../experiment/types';
import { HistoryPanel } from '../history/HistoryPanel';

import {
  buildPreprocessingGroupSubgraph,
  compilePreprocessingGraph,
  deserializePreprocessingNodes,
  makeStepNode,
  preparePreprocessingGroupSelection,
  isPipelineAnchor,
  PIPELINE_ANCHOR_IDS,
  serializePreprocessingNodes,
} from '../preprocessing/graph';
import { PREPROCESSING_DRAG_MIME, type PreprocessingDragPayload } from '../preprocessing/Palette';
import { preprocessingResultToYamlConfig, preprocessingYamlText } from '../preprocessing/yamlSync';

import { BuilderPalette } from './BuilderPalette';
import { BuilderToolbar } from './BuilderToolbar';
import {
  CONTEXT_VARIABLE_NAMES,
  findBlockCatalogParams,
  isExperimentBucketActive,
  wireClassicalPart,
  type AnyDragPayload,
  type ExperimentBucket,
} from './builderHelpers';
import { CanvasControls } from './CanvasControls';
import { FoldPanel } from './FoldPanel';
import { NODE_TYPES } from './nodeTypes';
import { loadBuilderSession, saveBuilderSession } from './session';
import { experimentTabFromRun } from './runVersion';
import { deleteTabModel, fetchModelsForKind, saveTab } from './tabPersistence';
import {
  makeBlankTabForKind,
  makeBuilderTabId,
  TAB_KIND_LABEL,
  type BuilderTab,
  type BuilderTabKind,
  type FragmentBuilderTab,
  type PreprocessingBuilderTab,
} from './tabs';
import { useBuilderCatalogs } from './useBuilderCatalogs';
import { useExperimentExport } from './useExperimentExport';
import { useExperimentTraining } from './useExperimentTraining';
import { useExperimentValidation } from './useExperimentValidation';
import { useShapeTrace } from './useShapeTrace';
import { useYamlSync } from './useYamlSync';

export function BuilderPage(): JSX.Element {
  const activeTabIdRef = useRef<string>('');

  // Stable forever: safe to bake into node.data at node-creation/restore
  // time - resolves against whichever tab is active *at call time* via the
  // ref, not whatever was active when the node was created.
  const handleDeleteNode = useCallback((id: string) => {
    const tabId = activeTabIdRef.current;
    setTabs((prev) =>
      prev.map((tab) => {
        if (tab.id !== tabId) return tab;
        // `id` can be a collapsed Fold's synthetic placeholder id rather
        // than a real node (see computeDisplayGraph) - deleting it means
        // deleting every member of that fold, not a single (nonexistent) node.
        let idsToRemove = new Set([id]);
        if (tab.kind === 'fragment') {
          const members = tab.nodes.filter((n) => n.data.foldId === id).map((n) => n.id);
          if (members.length > 0) idsToRemove = new Set(members);
        }
        return {
          ...tab,
          nodes: tab.nodes.filter((n) => !idsToRemove.has(n.id)),
          edges: tab.edges.filter((e) => !idsToRemove.has(e.source) && !idsToRemove.has(e.target)),
          dirty: true,
        } as BuilderTab;
      }),
    );
  }, []);

  const user = useCurrentUser();
  const [restoredSession] = useState(() => loadBuilderSession(user.id, handleDeleteNode));
  const [tabs, setTabs] = useState<BuilderTab[]>(
    () => restoredSession?.tabs ?? [makeBlankTabForKind('experiment', 'Untitled 1', handleDeleteNode)],
  );
  const [activeTabId, setActiveTabId] = useState<string>(() => restoredSession?.activeTabId ?? tabs[0].id);
  const activeTab = tabs.find((tab) => tab.id === activeTabId) ?? tabs[0];

  useEffect(() => {
    activeTabIdRef.current = activeTabId;
  }, [activeTabId]);

  const [searchParams, setSearchParams] = useSearchParams();

  // External deep-link (from History: /builder?open=<id>&kind=<kind>).
  // Consume once and strip it, so a later refresh doesn't keep re-opening it.
  useEffect(() => {
    const openId = searchParams.get('open');
    const kind = searchParams.get('kind') as BuilderTabKind | null;
    if (!openId || !kind) return;
    const savedModelId = Number(openId);
    if (Number.isNaN(savedModelId)) return;
    void openOrFocusTab(kind, savedModelId);
    setSearchParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        next.delete('open');
        next.delete('kind');
        return next;
      },
      { replace: true },
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchParams]);

  // ReactFlow's own ResizeObserver-driven 'dimensions' node changes produce a
  // genuinely new nodes array on every measurement even though nothing about
  // the graph changed. Keying the YAML-mirror/autosave/trace effects off a
  // structural signature instead of the raw array means pure measurement
  // churn can't retrigger a recompile -> layout-shift -> another measurement
  // loop.
  // What the active graph *is* - every compile, shape trace and validation
  // reruns off this. No positions: moving a node changes nothing compiled,
  // and dragging would otherwise recompile on every frame.
  const activeNodesKey = useMemo(
    () =>
      JSON.stringify(
        activeTab.nodes.map((node) => ({
          id: node.id,
          type: node.type,
          data: isCatalogRefKind(node.type)
              ? (node.data as CatalogRefNodeData).ref
              : (node.data as BlockNodeData).block,
        })),
      ),
    [activeTab.nodes],
  );
  const activeEdgesKey = useMemo(
    () => JSON.stringify(activeTab.edges.map((edge) => ({ id: edge.id, source: edge.source, target: edge.target }))),
    [activeTab.edges],
  );
  // Where the nodes sit - only auto-save cares (a moved node is an edit to keep).
  const activeLayoutKey = useMemo(() => JSON.stringify(activeTab.nodes.map((node) => node.position)), [activeTab.nodes]);

  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [selectionMenu, setSelectionMenu] = useState<{ x: number; y: number; nodeIds: string[] } | null>(null);
  const [nodeMenu, setNodeMenu] = useState<{ x: number; y: number; foldId: string; collapsed: boolean } | null>(null);
  const [foldPanelId, setFoldPanelId] = useState<string | null>(null);
  const [paneMenu, setPaneMenu] = useState<{ x: number; y: number } | null>(null);
  // Live cursor position of a collapsed Fold's placeholder while it's being
  // dragged. ReactFlow only re-renders a controlled node's position when the
  // app hands back a new `nodes` array through onNodesChange (see
  // handleNodesChange) - unlike an *uncontrolled* board, it does not track
  // the pointer on its own via internal state. handleNodesChange
  // deliberately filters out position changes for this placeholder (it's a
  // synthetic node, not a member of tab.nodes - see handleFoldDragStop for
  // why only the final drop position gets committed), which otherwise left
  // the placeholder frozen in place for the whole gesture and only jumping
  // to its new spot on mouse-up. This is set on every in-flight 'position'
  // change for the placeholder and overlaid onto displayGraph purely for
  // rendering (see canvasNodes below); handleFoldDragStop clears it once the
  // real commit lands.
  const [foldDragPreview, setFoldDragPreview] = useState<{ id: string; position: { x: number; y: number } } | null>(null);
  // Which axis GraphCanvas should treat as this tab's main flow direction
  // when picking which handle pair an edge routes through (see
  // GraphCanvas's routeEdgeHandles) - ephemeral, per-tab, not persisted:
  // it's just "whichever Auto-organize button was last clicked here",
  // defaulting to 'horizontal' since that's what every canvas has always
  // used (compiledToGraph/layoutChain, run on every YAML paste, always
  // lays out left-to-right - a tab that never ran Auto-organize is exactly
  // as if it had run the horizontal one).
  const [layoutOrientationByTab, setLayoutOrientationByTab] = useState<Record<string, AutoLayoutOrientation>>({});
  const [newTabMenu, setNewTabMenu] = useState<{ x: number; y: number } | null>(null);
  const [showYaml, setShowYaml] = useState<boolean>(false);
  const [showHistory, setShowHistory] = useState<boolean>(false);
  const [showTraceErrorDetails, setShowTraceErrorDetails] = useState<boolean>(false);
  const [showRunYaml, setShowRunYaml] = useState<boolean>(false);
  const [saveError, setSaveError] = useState<string>('');
  const autoSaveDebounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const sessionPersistDebounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const clipboardRef = useRef<{ nodes: Node<BlockNodeData>[]; edges: Edge[] } | null>(null);
  // Saved models being opened into a tab right now, by `${kind}:${id}`.
  const openingRef = useRef<Set<string>>(new Set());

  const catalogs = useBuilderCatalogs();
  const {
    fragmentCatalog,
    fragmentModels,
    preprocessingCatalog,
    preprocessingModels,
    datasets,
    evaluators,
    trainerCatalog,
    classicalCatalog,
    refreshFragmentModels,
    refreshPreprocessingModels,
    refreshModelsForKind,
  } = catalogs;
  const training = useExperimentTraining();

  // Reference nodes (a Group inside a model or a pipeline, a model or a
  // pipeline inside an experiment) are a live reference by id for
  // compilation, but their on-canvas label is a snapshot of the saved
  // model's name from when the node was created/loaded. Keep it in sync:
  // whenever a saved-models list refreshes (a save or a rename does that),
  // relabel every reference node, in every open tab, whose model's name moved.
  useEffect(() => {
    if (fragmentModels.length === 0 && preprocessingModels.length === 0) return;
    const fragmentNames = new Map(fragmentModels.map((model) => [model.id, model.name]));
    const preprocessingNames = new Map(preprocessingModels.map((model) => [model.id, model.name]));
    // A Group points at a saved model of its own tab's kind (a model's
    // sub-network, a pipeline's group of steps); in an experiment it is the
    // network. A pipeline reference only lives in an experiment.
    const namesFor = (kind: BuilderTabKind, nodeType: string | undefined): Map<number, string> | null => {
      if (nodeType === PREPROCESSING_REF_NODE_TYPE) return preprocessingNames;
      if (nodeType !== GROUP_NODE_TYPE) return null;
      return kind === 'preprocessing' ? preprocessingNames : fragmentNames;
    };
    setTabs((prev) =>
      prev.map((tab) => {
        let changed = false;
        const nodes = tab.nodes.map((node) => {
          const names = namesFor(tab.kind, node.type);
          if (!names) return node;
          const data = node.data as BlockNodeData;
          const freshName = names.get(Number(data.block.params.savedModelId));
          if (!freshName || freshName === data.block.type) return node;
          changed = true;
          return { ...node, data: { ...data, block: { ...data.block, type: freshName } } };
        });
        return changed ? ({ ...tab, nodes } as BuilderTab) : tab;
      }),
    );
  }, [fragmentModels, preprocessingModels]);

  function patchTab(id: string, patch: Partial<BuilderTab>): void {
    setTabs((prev) => prev.map((tab) => (tab.id === id ? ({ ...tab, ...patch } as BuilderTab) : tab)));
  }

  const { yamlError, handleYamlChange, handleYamlFocus, handleYamlBlur } = useYamlSync({
    tabs,
    activeTab,
    activeTabId,
    activeNodesKey,
    activeEdgesKey,
    fragmentModels,
    handleDeleteNode,
    patchTab,
  });

  useShapeTrace(activeTab, activeTabId, activeNodesKey, activeEdgesKey, patchTab);

  const experimentCheck = useExperimentValidation(activeTab, activeNodesKey, activeEdgesKey);
  const experimentExport = useExperimentExport();
  const issuesByNode = useMemo(() => {
    const byNode = new Map<string, LocatedExperimentIssue[]>();
    for (const located of experimentCheck.issues) {
      if (located.nodeId !== null) byNode.set(located.nodeId, [...(byNode.get(located.nodeId) ?? []), located]);
    }
    return byNode;
  }, [experimentCheck.issues]);


  // Auto-save: once a tab has been saved manually at least once, keep it in
  // sync automatically. Brand-new tabs are never auto-saved - only an
  // explicit Save creates the first row.
  useEffect(() => {
    const tab = activeTab;
    if (tab.savedModelId === null || !tab.dirty) return;
    const tabId = activeTabId;
    const modelId = tab.savedModelId;
    if (autoSaveDebounceRef.current) clearTimeout(autoSaveDebounceRef.current);
    autoSaveDebounceRef.current = setTimeout(() => {
      saveTab(tab, { updateId: modelId })
        .then((summary) => {
          patchTab(tabId, { savedModelId: summary.id, dirty: false });
          refreshModelsForKind(tab.kind);
        })
        .catch((err) => setSaveError(err instanceof Error ? err.message : 'Auto-save failed'));
    }, 2000);
    return () => {
      if (autoSaveDebounceRef.current) clearTimeout(autoSaveDebounceRef.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeNodesKey, activeEdgesKey, activeLayoutKey, activeTab.kind === 'fragment' ? activeTab.context : null, activeTab.name, activeTab.dirty, activeTab.savedModelId, activeTabId]);

  // Persist the whole open-tabs session to localStorage so an F5 doesn't
  // lose work-in-progress, including tabs never explicitly saved yet.
  useEffect(() => {
    if (sessionPersistDebounceRef.current) clearTimeout(sessionPersistDebounceRef.current);
    sessionPersistDebounceRef.current = setTimeout(() => saveBuilderSession(user.id, tabs, activeTabId), 500);
    return () => {
      if (sessionPersistDebounceRef.current) clearTimeout(sessionPersistDebounceRef.current);
    };
  }, [user.id, tabs, activeTabId]);


  const handleNodesChange: OnNodesChange = useCallback(
    (changes) => {
      // A collapsed Fold's placeholder isn't in tab.nodes at all (see
      // realIds below), so its own 'position' changes get filtered out of
      // the setTabs update entirely - normally correct (there's nothing in
      // tab.nodes to apply them to), but that also meant nothing tracked the
      // pointer while the drag was in flight. Mirror just this placeholder's
      // in-flight position into foldDragPreview instead, purely for
      // rendering (see canvasNodes) - handleFoldDragStop is what actually
      // commits the drop by translating the group's real members.
      const activeTab = tabs.find((tab) => tab.id === activeTabId);
      if (activeTab?.kind === 'fragment') {
        const placeholderMove = changes.find(
          (change) => change.type === 'position' && activeTab.collapsedFoldIds.has(change.id),
        ) as Extract<(typeof changes)[number], { type: 'position' }> | undefined;
        if (placeholderMove) {
          setFoldDragPreview(
            placeholderMove.dragging && placeholderMove.position
              ? { id: placeholderMove.id, position: placeholderMove.position }
              : null,
          );
        }
      }
      setTabs((prev) =>
        prev.map((tab) => {
          if (tab.id !== activeTabId) return tab;
          // ReactFlow's own applyNodeChanges (elements.reduce(...) starting
          // from a fresh array) always returns a *new* array reference, even
          // when every change is a no-op for this tab - in particular, a
          // Fold's collapsed placeholder (see computeDisplayGraph) is a
          // synthetic node with no matching entry in tab.nodes at all, so
          // ReactFlow's routine 'dimensions'/'select' measurements for it
          // would otherwise still produce a new tab.nodes reference every
          // time, which cascades into a new displayGraph, a new array fed
          // back to ReactFlow, another re-measure, forever. Filtering to
          // only changes that target a real node - and bailing out of
          // setTabs entirely when none remain - stops that at the source
          // instead of just chasing object identity further downstream.
          const realIds = new Set(tab.nodes.map((node) => node.id));
          // 'add'/'reset' carry a fresh Node under .item rather than an .id
          // of their own - always genuinely relevant, so both are kept
          // regardless of what's currently in tab.nodes.
          const relevantChanges = changes.filter((change) => change.type === 'add' || change.type === 'reset' || realIds.has(change.id));
          if (relevantChanges.length === 0) return tab;

          const removedIds = relevantChanges.filter((change) => change.type === 'remove').map((change) => change.id);
          // 'dimensions' changes are ReactFlow's own ResizeObserver-driven
          // size measurements, and 'select' changes fire on every
          // click-to-select - neither is a user edit, so neither should
          // trigger an autosave.
          const isStructural = relevantChanges.some((change) => change.type !== 'dimensions' && change.type !== 'select');
          const survivingEdges =
            removedIds.length > 0
              ? tab.edges.filter((edge) => !removedIds.includes(edge.source) && !removedIds.includes(edge.target))
              : tab.edges;
          // A node moving, appearing or disappearing invalidates any
          // obstacle-avoiding route Auto-organize computed against the old
          // layout (see shared/edgeRouting.ts) - rather than render a route
          // that no longer matches reality, drop straight back to the plain
          // default edge until the next Auto-organize pass recomputes it.
          const nextEdges = isStructural
            ? survivingEdges.map((edge) => (edge.type === ROUTED_EDGE_TYPE ? { ...edge, type: undefined, data: undefined } : edge))
            : survivingEdges;
          return {
            ...tab,
            nodes: applyNodeChanges(relevantChanges, tab.nodes),
            edges: nextEdges,
            dirty: isStructural || tab.dirty,
          } as BuilderTab;
        }),
      );
    },
    [activeTabId, tabs],
  );

  // Unlike an *uncontrolled* ReactFlow board, ours hands it a controlled
  // `nodes` prop, so a dragged node only visually moves when we hand back a
  // new position through onNodesChange (see handleNodesChange/
  // foldDragPreview, which is what keeps a collapsed Fold's placeholder
  // tracking the cursor mid-drag) - all that's left to do here is commit the
  // *final* position, translating every real member of the group by the
  // delta from where the placeholder was rendered (its members' own
  // minX/avgY - the same anchor computeDisplayGraph itself uses) to where
  // it was dropped. Ordinary node drags reach handleNodesChange directly
  // and need nothing extra.
  const handleFoldDragStop = useCallback(
    (_event: React.MouseEvent, node: Node) => {
      // The gesture that produced this callback is over either way - stop
      // overlaying foldDragPreview's now-stale in-flight position so the
      // next render falls back to displayGraph's own (about to be freshly
      // recomputed, for a real fold drop) placeholder position.
      setFoldDragPreview(null);
      const tab = tabs.find((t) => t.id === activeTabId);
      if (!tab || tab.kind !== 'fragment') return;
      if (!tab.collapsedFoldIds.has(node.id) || tab.nodes.some((n) => n.id === node.id)) return;
      const members = tab.nodes.filter((n) => n.data.foldId === node.id);
      if (members.length === 0) return;
      const minX = Math.min(...members.map((n) => n.position.x));
      const avgY = members.reduce((sum, n) => sum + n.position.y, 0) / members.length;
      const dx = node.position.x - minX;
      const dy = node.position.y - avgY;
      const memberIds = new Set(members.map((n) => n.id));
      const nextNodes = tab.nodes.map((n) =>
        memberIds.has(n.id) ? { ...n, position: { x: n.position.x + dx, y: n.position.y + dy } } : n,
      );
      // Same reasoning as handleNodesChange - moving nodes invalidates
      // whatever obstacle-avoiding route Auto-organize computed for them.
      const nextEdges = tab.edges.map((edge) => (edge.type === ROUTED_EDGE_TYPE ? { ...edge, type: undefined, data: undefined } : edge));
      patchTab(tab.id, { nodes: nextNodes, edges: nextEdges, dirty: true });
    },
    [tabs, activeTabId],
  );

  const handleEdgesChange: OnEdgesChange = useCallback(
    (changes) => {
      // Same reasoning as handleNodesChange - clicking an edge to select it
      // fires a 'select' change too, which must not mark the tab dirty.
      const isStructural = changes.some((change) => change.type !== 'select');
      setTabs((prev) =>
        prev.map((tab) =>
          tab.id === activeTabId
            ? ({ ...tab, edges: applyEdgeChanges(changes, tab.edges), dirty: isStructural || tab.dirty } as BuilderTab)
            : tab,
        ),
      );
    },
    [activeTabId],
  );

  const handleConnect: OnConnect = useCallback(
    (connection: Connection) => {
      setTabs((prev) =>
        prev.map((tab) => {
          if (tab.id !== activeTabId) return tab;
          if (tab.kind === 'experiment' && !isAllowedExperimentEdge(connection.source, connection.target, tab.nodes)) return tab;
          return { ...tab, edges: addEdge(connection, tab.edges) } as BuilderTab;
        }),
      );
    },
    [activeTabId],
  );

  // Shown while an edge is being drawn: a classical part only takes input
  // from what it reads (encoder <- signal, step <- encoder or step, ...).
  const isValidExperimentConnection = useCallback(
    (connection: Connection) => isAllowedExperimentEdge(connection.source, connection.target, activeTab.nodes),
    [activeTab.nodes],
  );

  const handleNodeClick = useCallback(
    (_event: React.MouseEvent, node: Node) => {
      // Only one of the side panels (block edit / fold) is ever open at
      // once - each click target below explicitly closes the other so
      // switching between them always replaces rather than stacks.
      // A left click is a guaranteed-reliable alternative to the Fold's own
      // right-click menu (see nodeMenu/handleNodeContextMenu) - opens the
      // same Expand/Collapse/Ungroup controls as a small panel instead.
      if (activeTab.kind === 'fragment' && node.type === FOLD_NODE_TYPE) {
        setSelectedNodeId(null);
        setFoldPanelId(node.id);
        return;
      }
      // Start opens the model's options (see ModelOptionsPanel).
      if (activeTab.kind === 'fragment' && node.type === GROUP_NODE_TYPE) return;
      if (activeTab.kind === 'experiment' && node.id === START_NODE_ID) return;
      setFoldPanelId(null);
      setSelectedNodeId(node.id);
    },
    [activeTab.kind],
  );

  // A reference node (Group / preprocessingRef) is a live pointer to
  // something owned by another kind of tab - double-click opens/focuses
  // that tab right here in the same canvas, no page navigation at all. A
  // Fold isn't a reference to anything external - double-click on its
  // placeholder instead renames it (see handleNodeContextMenu/nodeMenu for
  // how it collapses/expands, a deliberate right-click action).
  const handleNodeDoubleClick = useCallback(
    (_event: React.MouseEvent, node: Node) => {
      if (activeTab.kind === 'fragment' && node.type === FOLD_NODE_TYPE) {
        const currentName = (node.data as BlockNodeData).foldName ?? 'Fold';
        const nextName = window.prompt('Rename fold:', currentName);
        if (nextName && nextName !== currentName) renameFold(activeTab.id, node.id, nextName);
        return;
      }
      if (activeTab.kind === 'experiment') {
        if (node.type !== GROUP_NODE_TYPE && node.type !== PREPROCESSING_REF_NODE_TYPE) return;
        const savedModelId = Number((node.data as BlockNodeData).block.params.savedModelId);
        if (Number.isNaN(savedModelId)) return;
        void openOrFocusTab(node.type === GROUP_NODE_TYPE ? 'fragment' : 'preprocessing', savedModelId);
        return;
      }
      if (node.type !== GROUP_NODE_TYPE) return;
      const savedModelId = Number((node.data as BlockNodeData).block.params.savedModelId);
      if (Number.isNaN(savedModelId)) return;
      void openOrFocusTab(activeTab.kind, savedModelId);
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [activeTab.kind, tabs],
  );

  // Right-click on a collapsed Fold's placeholder, or on any node that's
  // currently a visible member of an expanded one, offers to flip its
  // collapsed/expanded display state or to ungroup it for good - see
  // toggleFoldCollapsed/handleUngroupFold.
  //
  // Right-click on any other node offers the same Group/Fold selection menu
  // as a rectangle-drag selection - ReactFlow's own onSelectionContextMenu
  // only fires for its rectangle-drag overlay, not for nodes selected by a
  // plain click, so a single-clicked (or ctrl/shift-clicked, or Ctrl+A'd)
  // node's right-click wouldn't otherwise show it. Reading .selected off
  // every node here (rather than relying on that ReactFlow mechanism) makes
  // right-click behave identically no matter how the selection was built.
  const handleNodeContextMenu = useCallback(
    (event: React.MouseEvent, node: Node) => {
      if (activeTab.kind !== 'fragment') return;
      const isPlaceholder = node.type === FOLD_NODE_TYPE;
      const foldId = isPlaceholder ? node.id : (node.data as BlockNodeData).foldId;
      event.preventDefault();
      // Without this, the event keeps bubbling up to the pane's own
      // onContextMenu (React's synthetic events don't stop at the node just
      // because it handled it) - both menus would fire off the same
      // right-click, with the pane's "New block" menu popping up over (or
      // instead of) this one.
      event.stopPropagation();
      if (foldId) {
        setNodeMenu({ x: event.clientX, y: event.clientY, foldId, collapsed: isPlaceholder });
        return;
      }
      const selectedIds = activeTab.nodes.filter((n) => n.selected).map((n) => n.id);
      const nodeIds = selectedIds.includes(node.id) ? selectedIds : [node.id];
      setSelectionMenu({ x: event.clientX, y: event.clientY, nodeIds });
    },
    [activeTab],
  );

  function toggleFoldCollapsed(tabId: string, foldId: string, collapsed: boolean): void {
    setTabs((prev) =>
      prev.map((tab) => {
        if (tab.id !== tabId || tab.kind !== 'fragment') return tab;
        const nextCollapsed = new Set(tab.collapsedFoldIds);
        if (collapsed) nextCollapsed.add(foldId);
        else nextCollapsed.delete(foldId);
        return { ...tab, collapsedFoldIds: nextCollapsed };
      }),
    );
  }

  function handleSetAllFoldsCollapsed(tabId: string, collapsed: boolean): void {
    setTabs((prev) =>
      prev.map((tab) => {
        if (tab.id !== tabId || tab.kind !== 'fragment') return tab;
        const allFoldIds = collectFoldGroups(tab.nodes).map((group) => group.foldId);
        return { ...tab, collapsedFoldIds: collapsed ? new Set(allFoldIds) : new Set() };
      }),
    );
  }

  function handleUngroupFold(tabId: string, foldId: string): void {
    // Confirmed because this permanently drops the fold tag from every
    // member (the individual blocks stay, but the grouping - and the
    // named Chain it produces in the YAML - is gone for good).
    if (!window.confirm("Ungroup this fold? Its blocks stay, but the fold and its name are removed, and there's no undo. To only see its blocks, use Expanded instead.")) return;
    setTabs((prev) =>
      prev.map((tab) => {
        if (tab.id !== tabId || tab.kind !== 'fragment') return tab;
        const nextCollapsed = new Set(tab.collapsedFoldIds);
        nextCollapsed.delete(foldId);
        return { ...tab, nodes: ungroupFold(tab.nodes, foldId), collapsedFoldIds: nextCollapsed, dirty: true };
      }),
    );
  }

  function renameFold(tabId: string, foldId: string, name: string): void {
    setTabs((prev) =>
      prev.map((tab) => {
        if (tab.id !== tabId || tab.kind !== 'fragment') return tab;
        return {
          ...tab,
          nodes: tab.nodes.map((node) => (node.data.foldId === foldId ? { ...node, data: { ...node.data, foldName: name } } : node)),
          dirty: true,
        };
      }),
    );
  }

  const handleSelectionContextMenu = useCallback((event: React.MouseEvent, nodes: Node[]) => {
    event.preventDefault();
    setSelectionMenu({ x: event.clientX, y: event.clientY, nodeIds: nodes.map((node) => node.id) });
  }, []);

  const handlePaneContextMenu = useCallback((event: React.MouseEvent | MouseEvent) => {
    // Right-clicking a node still bubbles up to the pane underneath it -
    // checking the actual DOM target (rather than relying on the node's own
    // handler to stop propagation in time) is what reliably keeps this
    // "New block" menu from popping up over a node's own context menu.
    const target = event.target as HTMLElement | null;
    if (target?.closest('.react-flow__node')) return;
    event.preventDefault();
    setPaneMenu({ x: event.clientX, y: event.clientY });
  }, []);

  // Auto-organize's own obstacle-avoiding pass (see shared/edgeRouting.ts) -
  // only ever runs right here, against the positions this same call just
  // computed, never live off a drag (see handleNodesChange, which strips
  // ROUTED_EDGE_TYPE/data.points the moment a node moves outside of this).
  // An edge that didn't need a bend is left alone - it keeps rendering as
  // the plain default edge, same as before this existed.
  function applyAutoLayoutPositions(tab: BuilderTab, positions: Map<string, { x: number; y: number }>, orientation: AutoLayoutOrientation): void {
    const nextNodes = tab.nodes.map((node) => {
      const position = positions.get(node.id);
      return position ? { ...node, position } : node;
    });
    const routes = computeRoutedEdges(nextNodes, tab.edges, orientation);
    const nextEdges = tab.edges.map((edge) => {
      const points = routes.get(edge.id);
      if (points) return { ...edge, type: ROUTED_EDGE_TYPE, data: { ...edge.data, points } };
      if (edge.type === ROUTED_EDGE_TYPE) return { ...edge, type: undefined, data: undefined };
      return edge;
    });
    patchTab(tab.id, { nodes: nextNodes, edges: nextEdges, dirty: true } as Partial<BuilderTab>);
  }

  // The Model Editor gets the same traversal layoutChain already uses to
  // lay out a freshly-parsed YAML (see computeCompiledAutoLayout's own doc
  // comment) - it's what already keeps Parallel forks/merges from crossing
  // over each other, so Auto-organize reuses it verbatim instead of a
  // different, generic algorithm. Preprocessing/Experiment have no compiled
  // tree to walk (no compileGraphAsync-equivalent that understands
  // branching the same way), so they fall back to the domain-agnostic
  // computeAutoLayout shared by every other canvas - as does the Model
  // Editor itself when the graph doesn't currently compile (mid-edit,
  // disconnected pieces, ...), so the button still does *something*
  // reasonable rather than nothing.
  //
  // Only nodes actually reachable from this tab's entry point(s) go through
  // that - compileGraphAsync hard-errors on anything dropped but never
  // wired in (see its own "not connected to Start" check), which used to
  // mean one stray block killed the nice compiled-tree layout for the
  // *entire* graph. The unreachable leftovers are laid out separately (see
  // layoutStrandedAside) and parked in their own row below everything else,
  // instead of either crashing the whole pass or getting threaded into the
  // real flow's own lanes.
  const handleAutoLayout = useCallback(
    (orientation: AutoLayoutOrientation) => {
      const tab = activeTab;
      setLayoutOrientationByTab((prev) => ({ ...prev, [tab.id]: orientation }));

      const rootIds = tab.kind === 'preprocessing' ? [...PIPELINE_ANCHOR_IDS, START_NODE_ID] : [START_NODE_ID];
      const reachable = reachableIds(tab.nodes, tab.edges, rootIds);
      const mainNodes = tab.nodes.filter((node) => reachable.has(node.id));
      const strandedNodes = tab.nodes.filter((node) => !reachable.has(node.id));
      const strandedIds = new Set(strandedNodes.map((node) => node.id));
      const mainEdges = tab.edges.filter((edge) => reachable.has(edge.source) && reachable.has(edge.target));
      const strandedEdges = tab.edges.filter((edge) => strandedIds.has(edge.source) && strandedIds.has(edge.target));

      function finish(positions: Map<string, { x: number; y: number }>): void {
        layoutStrandedAside(positions, strandedNodes, strandedEdges, orientation);
        applyAutoLayoutPositions(tab, centerNodesByMeasuredSize(positions, tab.nodes), orientation);
      }

      if (tab.kind !== 'fragment') {
        finish(computeAutoLayout(mainNodes, mainEdges, orientation));
        return;
      }
      void (async () => {
        const { compiled, error } = await compileGraphAsync(mainNodes, mainEdges);
        const positions = error
          ? computeAutoLayout(mainNodes, mainEdges, orientation, tab.collapsedFoldIds)
          : computeCompiledAutoLayout(compiled, orientation, tab.collapsedFoldIds);
        if (!error) positionEndNode(mainNodes, mainEdges, positions, orientation);
        finish(positions);
      })();
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [activeTab],
  );

  // Copy/paste is fragment-only (matches the original Model Editor) - stable
  // forever via refs so the keydown listener registers once.
  const tabsRef = useRef<BuilderTab[]>(tabs);
  useEffect(() => {
    tabsRef.current = tabs;
  }, [tabs]);

  const handleCopy = useCallback(() => {
    const tab = tabsRef.current.find((t) => t.id === activeTabIdRef.current);
    if (!tab || tab.kind !== 'fragment') return;
    const nodes = tab.nodes.filter((node) => node.selected && node.id !== START_NODE_ID && node.type !== 'end');
    if (nodes.length === 0) return;
    const keptIds = new Set(nodes.map((node) => node.id));
    const edges = tab.edges.filter((edge) => keptIds.has(edge.source) && keptIds.has(edge.target));
    clipboardRef.current = { nodes, edges };
  }, []);

  const handlePaste = useCallback(() => {
    if (!clipboardRef.current) return;
    const tabId = activeTabIdRef.current;
    const tab = tabsRef.current.find((t) => t.id === tabId);
    if (!tab || tab.kind !== 'fragment') return;
    const { nodes: clonedNodes, edges: clonedEdges } = cloneGraph(clipboardRef.current.nodes, clipboardRef.current.edges, { x: 40, y: 40 }, handleDeleteNode);
    setTabs((prev) =>
      prev.map((t) => (t.id === tabId ? ({ ...t, nodes: [...t.nodes, ...clonedNodes], edges: [...t.edges, ...clonedEdges], dirty: true } as BuilderTab) : t)),
    );
  }, [handleDeleteNode]);

  // Ctrl/Cmd+A selects every block in the active fragment tab - rectangle-
  // dragging a selection is impossible once the graph is bigger than the
  // viewport (nothing off-screen can be dragged over), so this is the only
  // way to reliably get "everything" selected for a Group/Fold action.
  const handleSelectAll = useCallback(() => {
    const tabId = activeTabIdRef.current;
    setTabs((prev) =>
      prev.map((t) => {
        if (t.id !== tabId || t.kind !== 'fragment') return t;
        return { ...t, nodes: t.nodes.map((node) => (node.id === START_NODE_ID ? node : { ...node, selected: true })) } as BuilderTab;
      }),
    );
  }, []);

  useEffect(() => {
    function isEditableTarget(target: EventTarget | null): boolean {
      if (!(target instanceof HTMLElement)) return false;
      return target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable;
    }
    function onKeyDown(event: KeyboardEvent): void {
      if (isEditableTarget(event.target)) return;
      if (!(event.ctrlKey || event.metaKey)) return;
      if (event.key === 'c' || event.key === 'C') handleCopy();
      else if (event.key === 'v' || event.key === 'V') {
        event.preventDefault();
        handlePaste();
      } else if (event.key === 'a' || event.key === 'A') {
        event.preventDefault();
        handleSelectAll();
      }
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleCopy, handlePaste, handleSelectAll]);

  const handleDropPayload = useCallback(
    (payload: AnyDragPayload, point: { x: number; y: number }) => {
      const tabId = activeTabId;
      let newNode: Node;
      let autoConnectBucket: ExperimentBucket | null = null;
      // A classical part plugs into the classical chain instead of into Start.
      let classicalPart: ClassicalKind | null = null;
      if (activeTab.kind === 'fragment') {
        const p = payload as PaletteDragPayload;
        newNode =
          p.kind === 'group'
            ? makeGroupNode(p.savedModelId, p.name, point, handleDeleteNode)
            : p.type === 'Merge'
              ? makeMergeNode(point, handleDeleteNode)
              : p.type === 'End'
                ? makeEndNode(point, handleDeleteNode)
                : makeBlockNode(p.type, buildDefaultParams(p), point, handleDeleteNode);
      } else if (activeTab.kind === 'preprocessing') {
        const p = payload as PreprocessingDragPayload;
        newNode = p.kind === 'groupRef' ? makeGroupNode(p.savedModelId, p.name, point, handleDeleteNode) : makeStepNode(p.type, buildDefaultParams(p), point, handleDeleteNode);
      } else {
        const p = payload as ExperimentDragPayload;
        if (p.kind === 'dataset') {
          newNode = makeCatalogRefNode('dataset', { className: p.name, displayName: p.name, params: {} }, point, handleDeleteNode);
          autoConnectBucket = 'dataset';
        } else if (p.kind === 'epoching') {
          newNode = makeCatalogRefNode('epoching', { className: p.type, displayName: p.label, params: {} }, point, handleDeleteNode);
          autoConnectBucket = 'epoching';
        } else if (p.kind === 'evaluator') {
          newNode = makeCatalogRefNode('evaluator', { className: p.type, displayName: p.label, params: {} }, point, handleDeleteNode);
          autoConnectBucket = 'evaluator';
        } else if (p.kind === 'trainer') {
          newNode = makeCatalogRefNode('trainer', { className: 'TrainerConfig', displayName: 'Trainer', params: {} }, point, handleDeleteNode);
          autoConnectBucket = 'trainer';
        } else if (p.kind === 'preprocessingRef') {
          newNode = makePreprocessingRefNode(p.savedModelId, p.name, point, handleDeleteNode);
          autoConnectBucket = 'preprocessingRef';
        } else if (p.kind === 'modelRef') {
          newNode = makeGroupNode(p.savedModelId, p.name, point, handleDeleteNode);
          autoConnectBucket = 'arch';
        } else {
          const hparams = p.kind === 'encoder' ? { hparams: p.hparams ?? null } : {};
          newNode = makeCatalogRefNode(p.kind, { className: p.type, displayName: p.label, params: {}, ...hparams }, point, handleDeleteNode);
          classicalPart = p.kind;
        }
      }
      setTabs((prev) =>
        prev.map((t) => {
          if (t.id !== tabId) return t;
          // The first block of a given kind auto-connects to Start (zero
          // friction for the common "one of each" case) - a second candidate
          // of the same kind is dropped in disconnected/parked instead, so
          // it doesn't silently collide with or replace the one already live.
          const shouldAutoConnect = autoConnectBucket !== null && !isExperimentBucketActive(autoConnectBucket, t.nodes, t.edges);
          const nextEdges = classicalPart
            ? wireClassicalPart(classicalPart, newNode.id, [...t.nodes, newNode], t.edges)
            : shouldAutoConnect
              ? [...t.edges, { id: `start-${newNode.id}`, source: START_NODE_ID, target: newNode.id }]
              : t.edges;
          return { ...t, nodes: [...t.nodes, newNode], edges: nextEdges, dirty: true } as BuilderTab;
        }),
      );
    },
    [handleDeleteNode, activeTabId, activeTab.kind],
  );

  function updateContextField(field: keyof FragmentContext, value: string): void {
    if (activeTab.kind !== 'fragment') return;
    const numeric = Number(value);
    if (Number.isNaN(numeric)) return;
    patchTab(activeTabId, { context: { ...activeTab.context, [field]: numeric } as FragmentContext, dirty: true });
  }

  async function handleGroupSelection(selectedIds: Set<string>): Promise<void> {
    const tab = activeTab;
    if (tab.kind === 'fragment') {
      if (tab.traceStatus === 'error') {
        setSaveError('Fix the current graph errors before grouping a selection.');
        return;
      }
      const prep = prepareGroupSelection(tab.nodes, tab.edges, selectedIds);
      if (prep.error) {
        setSaveError(prep.error);
        return;
      }
      const { nodes: subNodes, edges: subEdges } = buildGroupSubgraph(prep.internalNodes, prep.internalEdges, prep.incomingBoundaryEdges);
      const { error: compileError } = await compileGraphAsync(subNodes, subEdges);
      if (compileError) {
        setSaveError(`Can't group this selection: ${compileError}`);
        return;
      }
      let summary: ModelSummary;
      try {
        summary = await createModel({ name: `Group ${fragmentModels.length + 1}`, nodes: serializeNodes(subNodes), edges: serializeEdges(subEdges), context: tab.context, is_complete: false });
        void refreshFragmentModels();
      } catch (err) {
        setSaveError(err instanceof Error ? err.message : 'Failed to create group');
        return;
      }
      finishGroupSelection(tab, prep, summary.id, summary.name);
      return;
    }
    if (tab.kind === 'preprocessing') {
      const prep = preparePreprocessingGroupSelection(tab.nodes, tab.edges, selectedIds);
      if (prep.error) {
        setSaveError(prep.error);
        return;
      }
      const { nodes: subNodes, edges: subEdges } = buildPreprocessingGroupSubgraph(prep.internalNodes, prep.internalEdges, prep.incomingBoundaryEdges);
      const compileResult = await compilePreprocessingGraph(subNodes, subEdges);
      if (compileResult.error) {
        setSaveError(`Can't group this selection: ${compileResult.error}`);
        return;
      }
      let summary: PreprocessingModelSummary;
      try {
        summary = await createPreprocessingModel({ name: `Group ${preprocessingModels.length + 1}`, nodes: serializePreprocessingNodes(subNodes), edges: serializeEdges(subEdges), is_complete: false });
        void refreshPreprocessingModels();
      } catch (err) {
        setSaveError(err instanceof Error ? err.message : 'Failed to create group');
        return;
      }
      finishGroupSelection(tab, prep, summary.id, summary.name);
    }
  }

  // Fold is a Group's unsaved, purely-visual sibling - fragment tabs only
  // (folding a preprocessing chain isn't offered; the same "canvas got too
  // busy" itch there is smaller, and adding it is easy later if wanted).
  //
  // No name prompt: a Fold gets a default "Fold"/"Fold 2"/... name up front
  // (avoiding a collision with any fold already in this tab), renamed later
  // via double-click on its placeholder or the name field in its panel.
  // Prompting first meant a selection that finishFoldSelection would reject
  // anyway (e.g. already inside another fold) still asked for a name before
  // the rejection could even run.
  async function handleFoldSelection(selectedIds: Set<string>): Promise<void> {
    const tab = activeTab;
    if (tab.kind !== 'fragment') return;
    if (tab.traceStatus === 'error') {
      setSaveError('Fix the current graph errors before folding a selection.');
      return;
    }
    const existingNames = new Set(collectFoldGroups(tab.nodes).map((group) => group.foldName));
    let name = 'Fold';
    let suffix = 2;
    while (existingNames.has(name)) {
      name = `Fold ${suffix}`;
      suffix += 1;
    }
    const { nodes, foldId, error } = await finishFoldSelection(tab.nodes, tab.edges, selectedIds, name);
    if (error || !foldId) {
      setSaveError(error ?? 'Failed to fold selection.');
      return;
    }
    setSelectedNodeId(null);
    setSaveError('');
    const nextCollapsed = new Set(tab.collapsedFoldIds);
    nextCollapsed.add(foldId);
    patchTab(tab.id, { nodes, dirty: true, collapsedFoldIds: nextCollapsed });
  }

  function finishGroupSelection(
    tab: FragmentBuilderTab | PreprocessingBuilderTab,
    prep: { internalNodes: Node<BlockNodeData>[]; incomingBoundaryEdges: Edge[]; outgoingBoundaryEdges: Edge[] },
    savedModelId: number,
    name: string,
  ): void {
    const avgX = prep.internalNodes.reduce((sum, node) => sum + node.position.x, 0) / prep.internalNodes.length;
    const avgY = prep.internalNodes.reduce((sum, node) => sum + node.position.y, 0) / prep.internalNodes.length;
    const groupNode = makeGroupNode(savedModelId, name, { x: avgX, y: avgY }, handleDeleteNode);

    const internalIds = new Set(prep.internalNodes.map((node) => node.id));
    const remainingNodes = tab.nodes.filter((node) => !internalIds.has(node.id));
    const remainingEdges = tab.edges.filter((edge) => !internalIds.has(edge.source) && !internalIds.has(edge.target));
    const newEdges: Edge[] = [...remainingEdges];
    const incomingSources = new Set(prep.incomingBoundaryEdges.map((edge) => edge.source));
    incomingSources.forEach((source) => newEdges.push({ id: `e-${source}-${groupNode.id}`, source, target: groupNode.id }));
    const outgoingTargets = new Set(prep.outgoingBoundaryEdges.map((edge) => edge.target));
    outgoingTargets.forEach((target) => newEdges.push({ id: `e-${groupNode.id}-${target}`, source: groupNode.id, target }));

    patchTab(tab.id, { nodes: [...remainingNodes, groupNode], edges: newEdges, dirty: true });
    setSelectedNodeId(null);
    setSaveError('');
  }

  async function openOrFocusTab(kind: BuilderTabKind, savedModelId: number): Promise<void> {
    const existing = tabs.find((tab) => tab.kind === kind && tab.savedModelId === savedModelId);
    if (existing) {
      setActiveTabId(existing.id);
      setSelectedNodeId(null);
      return;
    }
    // A double-click repeated while the model is still loading must not
    // open it a second time.
    const key = `${kind}:${savedModelId}`;
    if (openingRef.current.has(key)) return;
    openingRef.current.add(key);
    try {
      await handleOpenModel(kind, savedModelId);
    } finally {
      openingRef.current.delete(key);
    }
  }

  async function handleOpenModel(kind: BuilderTabKind, id: number): Promise<void> {
    try {
      let newTab: BuilderTab;
      if (kind === 'fragment') {
        const detail = await getModel(id);
        const nodes = deserializeNodes(detail.nodes, handleDeleteNode);
        const edges = deserializeEdges(detail.edges);
        const { compiled } = await compileGraphAsync(nodes, edges);
        newTab = {
          kind: 'fragment',
          id: makeBuilderTabId(),
          name: detail.name,
          savedModelId: detail.id,
          dirty: false,
          nodes,
          edges,
          context: detail.context,
          yamlDraft: fragmentYamlText(compiled, modelOptionsOf(nodes)),
          shapeById: {},
          traceStatus: 'idle',
          traceMessage: '',
          traceDetails: '',
          // Every fold starts out collapsed when a model is freshly opened -
          // same as pasting/applying YAML (see tryApplyYaml).
          collapsedFoldIds: new Set(collectFoldGroups(nodes).map((group) => group.foldId)),
        };
      } else if (kind === 'preprocessing') {
        const detail = await getPreprocessingModel(id);
        const nodes = deserializePreprocessingNodes(detail.nodes, handleDeleteNode);
        const edges = deserializeEdges(detail.edges);
        const result = await compilePreprocessingGraph(nodes, edges);
        newTab = {
          kind: 'preprocessing',
          id: makeBuilderTabId(),
          name: detail.name,
          savedModelId: detail.id,
          dirty: false,
          nodes,
          edges,
          yamlDraft: preprocessingYamlText(preprocessingResultToYamlConfig(result)),
        };
      } else {
        const detail = await getExperimentModel(id);
        // Experiments saved before Start existed get one inserted here,
        // wired to everything already present (see ensureStartNode) so
        // opening an old experiment still compiles exactly as before.
        const { nodes, edges } = ensureStartNode(
          deserializeExperimentNodes(detail.nodes, handleDeleteNode),
          deserializeExperimentEdges(detail.edges),
        );
        newTab = { kind: 'experiment', id: makeBuilderTabId(), name: detail.name, savedModelId: detail.id, dirty: false, nodes, edges, yamlDraft: '', compileError: '' };
      }
      setTabs((prev) => [...prev, newTab]);
      setActiveTabId(newTab.id);
      setSelectedNodeId(null);
      setSaveError('');
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : 'Failed to open model');
    }
  }

  // What a run ran, from History, as a new unsaved tab (see runVersion.ts).
  async function handleOpenRunVersion(run: RunConfig): Promise<void> {
    try {
      const newTab = await experimentTabFromRun(run, fragmentModels, handleDeleteNode);
      setTabs((prev) => [...prev, newTab]);
      setActiveTabId(newTab.id);
      setSelectedNodeId(null);
      setSaveError('');
    } catch (err) {
      setSaveError(err instanceof Error ? `Can't open what run ${run.id} ran: ${err.message}` : `Failed to open run ${run.id}`);
    }
  }

  async function handleSave(): Promise<void> {
    const tab = activeTab;
    try {
      const summary = await saveTab(tab, tab.savedModelId === null ? 'create' : { updateId: tab.savedModelId });
      patchTab(tab.id, { savedModelId: summary.id, dirty: false });
      setSaveError('');
      refreshModelsForKind(tab.kind);
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : 'Failed to save model');
    }
  }

  function handleSelectTab(id: string): void {
    setActiveTabId(id);
    setSelectedNodeId(null);
  }

  function handleNewTabClick(event: React.MouseEvent): void {
    setNewTabMenu({ x: event.clientX, y: event.clientY });
  }

  function handleNewTabOfKind(kind: BuilderTabKind): void {
    const newTab = makeBlankTabForKind(kind, `Untitled ${tabs.length + 1}`, handleDeleteNode);
    setTabs((prev) => [...prev, newTab]);
    setActiveTabId(newTab.id);
    setSelectedNodeId(null);
    setNewTabMenu(null);
  }

  function closeTabNoSave(id: string): void {
    if (tabs.length <= 1) return;
    const closingIndex = tabs.findIndex((t) => t.id === id);
    const nextTabs = tabs.filter((t) => t.id !== id);
    setTabs(nextTabs);
    if (id === activeTabId) {
      const fallback = nextTabs[Math.max(0, closingIndex - 1)] ?? nextTabs[0];
      setActiveTabId(fallback.id);
      setSelectedNodeId(null);
    }
  }

  async function handleCloseTab(id: string): Promise<void> {
    if (tabs.length <= 1) return;
    const tab = tabs.find((t) => t.id === id);
    if (tab && tab.savedModelId !== null && tab.dirty) {
      if (autoSaveDebounceRef.current) clearTimeout(autoSaveDebounceRef.current);
      try {
        await saveTab(tab, { updateId: tab.savedModelId });
      } catch (err) {
        if (isNotFoundError(err)) {
          const shouldClose = window.confirm(`"${tab.name}" no longer exists on the server, so it can't be saved. Close the tab and lose its contents?`);
          if (shouldClose) {
            // fall through to the close below
          } else {
            try {
              const summary = await saveTab(tab, 'create');
              patchTab(id, { savedModelId: summary.id, dirty: false });
              refreshModelsForKind(tab.kind);
            } catch (restoreErr) {
              setSaveError(restoreErr instanceof Error ? restoreErr.message : 'Failed to restore model');
            }
            return;
          }
        } else {
          setSaveError(err instanceof Error ? err.message : 'Failed to save before closing');
          return;
        }
      }
    }
    closeTabNoSave(id);
  }

  async function handleDeleteTab(id: string): Promise<void> {
    const tab = tabs.find((t) => t.id === id);
    if (!tab) return;
    const hasContent =
      tab.kind === 'fragment'
        ? tab.nodes.some((node) => node.id !== START_NODE_ID)
        : tab.kind === 'preprocessing'
          ? !tab.nodes.every((node) => isPipelineAnchor(node.type) || node.type === 'start')
          : tab.nodes.length > 0;
    if (hasContent && !window.confirm(`Delete "${tab.name}"? This can't be undone.`)) return;

    if (tab.savedModelId !== null) {
      try {
        await deleteTabModel(tab, tab.savedModelId);
        refreshModelsForKind(tab.kind);
      } catch (err) {
        setSaveError(err instanceof Error ? err.message : 'Failed to delete model');
        return;
      }
    }
    if (tabs.length <= 1) {
      const blank = makeBlankTabForKind(tab.kind, 'Untitled 1', handleDeleteNode);
      setTabs([blank]);
      setActiveTabId(blank.id);
      setSelectedNodeId(null);
      return;
    }
    closeTabNoSave(id);
  }

  function handleRenameTab(id: string, name: string): void {
    patchTab(id, { name, dirty: true });
  }

  function handleReorderTabs(draggedId: string, targetId: string): void {
    if (draggedId === targetId) return;
    setTabs((prev) => {
      const fromIndex = prev.findIndex((tab) => tab.id === draggedId);
      const toIndex = prev.findIndex((tab) => tab.id === targetId);
      if (fromIndex === -1 || toIndex === -1) return prev;
      const next = [...prev];
      const [moved] = next.splice(fromIndex, 1);
      next.splice(toIndex, 0, moved);
      return next;
    });
  }

  const dragMimeType = activeTab.kind === 'fragment' ? PALETTE_DRAG_MIME : activeTab.kind === 'preprocessing' ? PREPROCESSING_DRAG_MIME : EXPERIMENT_DRAG_MIME;

  const selectedNode = activeTab.nodes.find((node) => node.id === selectedNodeId) ?? null;
  const selectedCatalogRef =
    activeTab.kind === 'experiment' && isCatalogRefKind(selectedNode?.type)
      ? (selectedNode.data as CatalogRefNodeData)
      : null;
  const selectedDatasetCatalogEntry =
    selectedCatalogRef?.kind === 'dataset' ? (datasets.find((entry) => entry.name === selectedCatalogRef.ref.className) ?? null) : null;
  const selectedEvaluatorCatalogEntry =
    selectedCatalogRef?.kind === 'evaluator' ? (evaluators.find((entry) => entry.type === selectedCatalogRef.ref.className) ?? null) : null;

  // Whether the classical model searches any param (a step or classifier grid).
  const classicalSearched = activeTab.nodes.some(
    (node) => isSearchableKind(node.type ?? '') && Object.keys((node.data as CatalogRefNodeData).ref.grid ?? {}).length > 0,
  );

  // The constructor params a catalog-ref node edits, from its kind's catalog.
  function catalogParamsFor(ref: CatalogRefNodeData): CatalogParam[] | undefined {
    const byType = (entries: NestedCatalogEntry[] | undefined): CatalogParam[] | undefined =>
      entries?.find((entry) => entry.type === ref.ref.className)?.params;
    switch (ref.kind) {
      case 'dataset':
        return selectedDatasetCatalogEntry?.params;
      case 'epoching':
        return byType(preprocessingCatalog?.epochings);
      case 'evaluator':
        return selectedEvaluatorCatalogEntry?.params;
      case 'trainer':
        return trainerCatalog?.params;
      case 'encoder':
        return byType(classicalCatalog?.encoders);
      case 'step':
        return byType(classicalCatalog?.steps);
      case 'classifier':
        return byType(classicalCatalog?.classifiers);
    }
  }
  function handleBlockChange(updated: FragmentBlockSpec): void {
    patchTab(activeTabId, {
      nodes: activeTab.nodes.map((node) => (node.id === updated.id ? { ...node, data: { ...node.data, block: updated } } : node)),
      dirty: true,
    });
  }

  const selectedBlockCatalogParams =
    (activeTab.kind === 'fragment' || activeTab.kind === 'preprocessing') && selectedNode?.type === 'block'
      ? findBlockCatalogParams(activeTab.kind, (selectedNode.data as BlockNodeData).block, fragmentCatalog, preprocessingCatalog)
      : undefined;

  // What actually gets fed to ReactFlow - a collapsed Fold's members swap
  // for one placeholder box (see computeDisplayGraph). tab.nodes/tab.edges
  // themselves never change because of this: it's a pure render-time view,
  // recomputed here rather than stored, so it can never drift out of sync
  // with the real graph.
  // computeDisplayGraph reuses the original object for any real node that
  // doesn't need shifting, but a collapsed Fold's placeholder is always
  // synthesized fresh (there's no "original" to reuse) - which, unlike
  // every other node, gave it a brand-new data/object reference on every
  // single recompute even when nothing about it had actually changed.
  // ReactFlow's own node wrapper treats a new reference as "this node
  // changed", re-rendering (and re-measuring) it - and that re-render was
  // enough to trigger another 'dimensions' change through handleNodesChange,
  // which produces a new tab.nodes reference, which recomputes this memo,
  // which synthesizes another fresh placeholder object - a real infinite
  // loop, confirmed via the [fold-debug] logs (displayGraph recomputing
  // continuously with no user interaction, while the computed position
  // itself never actually changed). This cache reuses the exact same
  // placeholder object across recomputes whenever its position/name are
  // unchanged, the same stability regular nodes already had, which breaks
  // the loop at its source.
  const foldPlaceholderCacheRef = useRef<Map<string, Node<BlockNodeData>>>(new Map());

  // Depending on activeTab.nodes/.edges/.collapsedFoldIds directly (not the
  // whole activeTab object) means an unrelated patchTab - the YAML-mirror
  // effect updating yamlDraft, a shape-trace finishing, dirty flipping -
  // leaves these exact same references in place, so this correctly skips
  // recomputing (and skips handing ReactFlow a wholesale-fresh node/edge
  // array) for renders that didn't actually touch the graph.
  const displayGraph = useMemo(() => {
    if (activeTab.kind !== 'fragment') return { nodes: activeTab.nodes, edges: activeTab.edges };
    const raw = computeDisplayGraph(activeTab.nodes, activeTab.edges, activeTab.collapsedFoldIds, handleDeleteNode);
    const cache = foldPlaceholderCacheRef.current;
    const nextCache = new Map<string, Node<BlockNodeData>>();
    const stableNodes = raw.nodes.map((node) => {
      if (node.type !== FOLD_NODE_TYPE) return node;
      const prev = cache.get(node.id);
      const unchanged =
        prev && prev.position.x === node.position.x && prev.position.y === node.position.y && prev.data.block.type === node.data.block.type;
      const stable = unchanged ? prev! : node;
      nextCache.set(node.id, stable);
      return stable;
    });
    foldPlaceholderCacheRef.current = nextCache;
    return { nodes: stableNodes, edges: raw.edges };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeTab.nodes, activeTab.edges, activeTab.kind === 'fragment' ? activeTab.collapsedFoldIds : null, handleDeleteNode]);

  // Overlays foldDragPreview's in-flight position onto displayGraph purely
  // for rendering, kept as a separate step from displayGraph's own useMemo
  // so a live drag never disturbs foldPlaceholderCacheRef's object-identity
  // cache (which exists to stop an unrelated infinite measurement loop -
  // see its own doc comment) or gets committed anywhere - handleFoldDragStop
  // still owns the real, persisted drop position.
  // Nodes the engine found issues in are outlined - derived here, never
  // stored in the tab.
  const canvasNodes = useMemo(() => {
    const previewed = foldDragPreview
      ? displayGraph.nodes.map((node) => (node.id === foldDragPreview.id ? { ...node, position: foldDragPreview.position } : node))
      : displayGraph.nodes;
    if (issuesByNode.size === 0) return previewed;
    return previewed.map((node) => {
      const located = issuesByNode.get(node.id);
      if (!located) return node;
      const severity = hasErrors(located.map(({ issue }) => issue)) ? 'error' : 'warning';
      return { ...node, className: `flow-node--${severity}` };
    });
  }, [displayGraph.nodes, foldDragPreview, issuesByNode]);

  const foldGroups = useMemo(
    () => (activeTab.kind === 'fragment' ? collectFoldGroups(activeTab.nodes) : []),
    [activeTab.kind, activeTab.nodes],
  );
  const allFoldsCollapsed =
    activeTab.kind === 'fragment' && foldGroups.length > 0 && foldGroups.every((group) => activeTab.collapsedFoldIds.has(group.foldId));
  return (
    <div className="page fragment-builder">
      <h1>Builder</h1>

      <TabBar
        tabs={tabs}
        activeTabId={activeTabId}
        onSelect={handleSelectTab}
        onClose={(id) => void handleCloseTab(id)}
        onDelete={(id) => void handleDeleteTab(id)}
        onRename={handleRenameTab}
        onReorder={handleReorderTabs}
        onNew={handleNewTabClick}
        isUnsaved={(tab) => tab.savedModelId === null}
        tabIcon={(tab) => <span className={`tab-item__kind tab-item__kind--${tab.kind}`} title={TAB_KIND_LABEL[tab.kind]} />}
        rightSlot={
          <button type="button" className="tab-bar__history-btn" onClick={() => setShowHistory(true)} title="Training history">
            History
          </button>
        }
      />

      <BuilderToolbar
        activeTab={activeTab}
        saveError={saveError}
        trainStatus={training.trainStatus}
        trainError={training.trainError}
        showYaml={showYaml}
        onContextFieldChange={updateContextField}
        onShowTraceErrorDetails={() => setShowTraceErrorDetails(true)}
        onShowRunYaml={() => setShowRunYaml(true)}
        onSave={() => void handleSave()}
        fetchModels={() => fetchModelsForKind(activeTab.kind)}
        onOpenModel={(id) => void openOrFocusTab(activeTab.kind, id)}
        onToggleYaml={() => setShowYaml((v) => !v)}
        onShowModelOptions={() => {
          setFoldPanelId(null);
          setSelectedNodeId(START_NODE_ID);
        }}
        onTrainClick={() => training.handleTrainButtonClick(activeTab)}
        exportState={experimentExport.exportState}
        onExportClick={() => void experimentExport.handleExport(activeTab)}
        validation={experimentCheck.validation}
        onSelectIssue={(issue) => {
          const located = experimentCheck.issues.find((candidate) => candidate.issue === issue);
          if (located?.nodeId) setSelectedNodeId(located.nodeId);
        }}
      />

      <div className="fragment-builder__body">
        <BuilderPalette kind={activeTab.kind} catalogs={catalogs} onNewTabOfKind={handleNewTabOfKind} />

        <GraphCanvas<AnyDragPayload>
          tabId={activeTabId}
          nodes={canvasNodes}
          edges={displayGraph.edges}
          flowOrientation={layoutOrientationByTab[activeTabId] ?? 'horizontal'}
          nodeTypes={NODE_TYPES}
          onNodesChange={handleNodesChange}
          onEdgesChange={handleEdgesChange}
          onConnect={handleConnect}
          isValidConnection={activeTab.kind === 'experiment' ? isValidExperimentConnection : undefined}
          onNodeClick={handleNodeClick}
          onNodeDoubleClick={handleNodeDoubleClick}
          onNodeContextMenu={activeTab.kind === 'fragment' ? handleNodeContextMenu : undefined}
          onNodeDragStop={activeTab.kind === 'fragment' ? handleFoldDragStop : undefined}
          onSelectionContextMenu={activeTab.kind !== 'experiment' ? handleSelectionContextMenu : undefined}
          onPaneContextMenu={handlePaneContextMenu}
          onPaneClick={() => {
            setSelectedNodeId(null);
            setSelectionMenu(null);
            setPaneMenu(null);
            setFoldPanelId(null);
          }}
          dragMimeType={dragMimeType}
          onDropPayload={handleDropPayload}
        >
          <CanvasControls
            showFoldToggle={activeTab.kind === 'fragment' && foldGroups.length > 0}
            allFoldsCollapsed={allFoldsCollapsed}
            onToggleAllFolds={() => handleSetAllFoldsCollapsed(activeTab.id, !allFoldsCollapsed)}
            onAutoLayout={handleAutoLayout}
          />
        </GraphCanvas>

        {(activeTab.kind === 'fragment' || activeTab.kind === 'preprocessing') &&
          selectedNode &&
          (selectedNode.type === 'block' || selectedNode.type === 'merge') && (
          <BlockEditPanel
            block={(selectedNode.data as BlockNodeData).block}
            shape={activeTab.kind === 'fragment' ? (activeTab.shapeById[selectedNode.id] ?? null) : null}
            fuseOptions={activeTab.kind === 'fragment' ? (fragmentCatalog?.fuse_options ?? []) : []}
            catalogParams={selectedBlockCatalogParams}
            weightOptions={activeTab.kind === 'fragment' ? (fragmentCatalog ?? undefined) : undefined}
            contextVariables={activeTab.kind === 'fragment' ? CONTEXT_VARIABLE_NAMES : undefined}
            onChange={handleBlockChange}
            onClose={() => setSelectedNodeId(null)}
          />
        )}

        {activeTab.kind === 'fragment' && selectedNode?.id === START_NODE_ID && (
          <ModelOptionsPanel
            block={(selectedNode.data as BlockNodeData).block}
            catalogParams={fragmentCatalog?.arch_options}
            weightOptions={fragmentCatalog ?? undefined}
            contextVariables={CONTEXT_VARIABLE_NAMES}
            onChange={handleBlockChange}
            onClose={() => setSelectedNodeId(null)}
          />
        )}

        {activeTab.kind === 'fragment' && foldPanelId && (
          <FoldPanel
            name={activeTab.nodes.find((node) => node.data.foldId === foldPanelId)?.data.foldName ?? 'Fold'}
            collapsed={activeTab.collapsedFoldIds.has(foldPanelId)}
            onRename={(name) => renameFold(activeTab.id, foldPanelId, name)}
            onToggleCollapsed={() => toggleFoldCollapsed(activeTab.id, foldPanelId, !activeTab.collapsedFoldIds.has(foldPanelId))}
            onUngroup={() => {
              handleUngroupFold(activeTab.id, foldPanelId);
              setFoldPanelId(null);
            }}
            onClose={() => setFoldPanelId(null)}
          />
        )}

        {selectedCatalogRef && (
          <CatalogRefInfoPanel
            spec={selectedCatalogRef.ref}
            facts={
              selectedCatalogRef.kind === 'dataset' && selectedDatasetCatalogEntry ? <DatasetFacts entry={selectedDatasetCatalogEntry} /> : null
            }
            catalogParams={catalogParamsFor(selectedCatalogRef)}
            choiceOverrides={
              selectedCatalogRef.kind === 'dataset' && selectedDatasetCatalogEntry ? datasetParamChoices(selectedDatasetCatalogEntry) : undefined
            }
            trainerCatalog={selectedCatalogRef.kind === 'trainer' ? (trainerCatalog ?? undefined) : undefined}
            searchable={isSearchableKind(selectedCatalogRef.kind)}
            search={selectedCatalogRef.kind === 'classifier' && classicalCatalog ? { searched: classicalSearched, catalog: classicalCatalog } : undefined}
            issues={issueTargets(issuesByNode.get(selectedNodeId ?? '') ?? [])}
            onChange={(updated) => {
              patchTab(activeTabId, {
                nodes: activeTab.nodes.map((node) => (node.id === updated.id ? { ...node, data: { ...node.data, ref: updated } } : node)),
                dirty: true,
              });
            }}
            onClose={() => setSelectedNodeId(null)}
          />
        )}
      </div>

      {showYaml && (
        <YamlPanel
          value={activeTab.yamlDraft}
          error={yamlError}
          onChange={handleYamlChange}
          onFocus={handleYamlFocus}
          onBlur={handleYamlBlur}
          storageId="builder"
        />
      )}

      {selectionMenu && activeTab.kind !== 'experiment' && (
        <SelectionContextMenu
          x={selectionMenu.x}
          y={selectionMenu.y}
          items={[
            { label: activeTab.kind === 'fragment' ? 'Group selected blocks' : 'Group selected steps', onClick: () => void handleGroupSelection(new Set(selectionMenu.nodeIds)) },
            ...(activeTab.kind === 'fragment'
              ? [
                  { label: 'Fold selected blocks', onClick: () => void handleFoldSelection(new Set(selectionMenu.nodeIds)) },
                  { label: 'Copy', onClick: handleCopy },
                ]
              : []),
          ]}
          onClose={() => setSelectionMenu(null)}
        />
      )}

      {nodeMenu && activeTab.kind === 'fragment' && (
        <SelectionContextMenu
          x={nodeMenu.x}
          y={nodeMenu.y}
          items={[
            nodeMenu.collapsed
              ? { label: 'Expand', onClick: () => toggleFoldCollapsed(activeTab.id, nodeMenu.foldId, false) }
              : { label: 'Collapse', onClick: () => toggleFoldCollapsed(activeTab.id, nodeMenu.foldId, true) },
            { label: 'Ungroup', onClick: () => handleUngroupFold(activeTab.id, nodeMenu.foldId) },
          ]}
          onClose={() => setNodeMenu(null)}
        />
      )}

      {paneMenu && (
        <SelectionContextMenu
          x={paneMenu.x}
          y={paneMenu.y}
          items={[
            ...(activeTab.kind === 'fragment' ? [{ label: 'Paste', onClick: handlePaste, disabled: clipboardRef.current === null }] : []),
            { label: 'Auto-organize (vertical)', onClick: () => handleAutoLayout('vertical') },
            { label: 'Auto-organize (horizontal)', onClick: () => handleAutoLayout('horizontal') },
          ]}
          onClose={() => setPaneMenu(null)}
        />
      )}

      {newTabMenu && (
        <SelectionContextMenu
          x={newTabMenu.x}
          y={newTabMenu.y}
          items={[
            { label: 'New Model', onClick: () => handleNewTabOfKind('fragment') },
            { label: 'New Preprocessing', onClick: () => handleNewTabOfKind('preprocessing') },
            { label: 'New Experiment', onClick: () => handleNewTabOfKind('experiment') },
          ]}
          onClose={() => setNewTabMenu(null)}
        />
      )}

      {training.showProgressPopup && training.activeRunId !== null && (
        <TrainingProgressPopup
          key={training.activeRunId}
          runId={training.activeRunId}
          results={training.trainStatus === 'done' ? training.trainResults : null}
          resultsError={training.trainStatus === 'error' ? training.trainError : ''}
          onClose={() => training.setShowProgressPopup(false)}
          onCancel={() => void training.handleCancelTrain()}
        />
      )}

      {showTraceErrorDetails && activeTab.kind === 'fragment' && activeTab.traceStatus === 'error' && (
        <TextModal title="Shape trace error" text={activeTab.traceDetails || activeTab.traceMessage} onClose={() => setShowTraceErrorDetails(false)} />
      )}

      {showRunYaml && activeTab.kind === 'experiment' && activeTab.fromRun && (
        <TextModal title={`What run ${activeTab.fromRun.runId} ran`} text={activeTab.fromRun.yamlText} onClose={() => setShowRunYaml(false)} />
      )}

      {showHistory && (
        <HistoryPanel
          onOpenExperiment={(experimentModelId) => {
            setShowHistory(false);
            void openOrFocusTab('experiment', experimentModelId);
          }}
          onOpenRunConfig={(run) => {
            setShowHistory(false);
            void handleOpenRunVersion(run);
          }}
          onClose={() => setShowHistory(false)}
        />
      )}
    </div>
  );
}
