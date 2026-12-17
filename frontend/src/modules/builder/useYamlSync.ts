import { useEffect, useRef, useState } from 'react';

import type { ModelSummary } from '../../shared/api/fragment';
import type { PreprocessingModelSummary } from '../../shared/api/preprocessing';
import { mergeParsedExperimentGraph } from '../experiment/graph';
import { compileExperimentGraph, experimentYamlText, yamlTextToExperimentGraph } from '../experiment/yamlSync';
import { collectFoldGroups, compileGraphAsync, compiledToGraph, modelOptionsOf } from '../fragment-builder/graph';
import { fragmentYamlText, yamlTextToCompiledAsync } from '../fragment-builder/yamlSync';
import { compilePreprocessingGraph } from '../preprocessing/graph';
import { preprocessingResultToYamlConfig, preprocessingYamlText, yamlTextToPreprocessingGraph } from '../preprocessing/yamlSync';
import type { BuilderTab } from './tabs';

export interface YamlSync {
  yamlError: string;
  handleYamlChange: (text: string) => void;
  handleYamlFocus: () => void;
  handleYamlBlur: () => void;
}

interface UseYamlSyncArgs {
  tabs: BuilderTab[];
  activeTab: BuilderTab;
  activeTabId: string;
  // Structural signatures of the active graph (see BuilderPage) - the mirror
  // recompiles off these, not the raw arrays, so ReactFlow's measurement
  // churn can't retrigger it.
  activeNodesKey: string;
  activeEdgesKey: string;
  fragmentModels: ModelSummary[];
  preprocessingModels: PreprocessingModelSummary[];
  handleDeleteNode: (id: string) => void;
  patchTab: (id: string, patch: Partial<BuilderTab>) => void;
}

// Two-way sync between the active tab's graph and the YAML panel: the graph
// is mirrored into tab.yamlDraft whenever it changes (unless the user is
// typing in the panel), and edits typed into the panel are parsed back into
// the graph after a short debounce (or immediately on blur).
export function useYamlSync({
  tabs,
  activeTab,
  activeTabId,
  activeNodesKey,
  activeEdgesKey,
  fragmentModels,
  preprocessingModels,
  handleDeleteNode,
  patchTab,
}: UseYamlSyncArgs): YamlSync {
  // By tab: an error is about the text typed in that tab, not the others'.
  const [yamlErrors, setYamlErrors] = useState<Record<string, string>>({});
  const yamlFocusedRef = useRef<boolean>(false);
  const yamlParseTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const yamlCompileRequestIdRef = useRef<Map<string, number>>(new Map());

  // Keep the YAML mirror in sync with the active tab's graph, unless the
  // user is actively typing in the YAML panel.
  useEffect(() => {
    if (yamlFocusedRef.current) return;
    const tabId = activeTabId;
    const nextRequestId = (yamlCompileRequestIdRef.current.get(tabId) ?? 0) + 1;
    yamlCompileRequestIdRef.current.set(tabId, nextRequestId);

    async function run(): Promise<void> {
      const tab = activeTab;
      let yamlDraft: string | null = null;
      if (tab.kind === 'fragment') {
        const { compiled, error } = await compileGraphAsync(tab.nodes, tab.edges);
        if (!error) yamlDraft = fragmentYamlText(compiled, modelOptionsOf(tab.nodes));
      } else if (tab.kind === 'preprocessing') {
        const result = await compilePreprocessingGraph(tab.nodes, tab.edges);
        if (!result.error) yamlDraft = preprocessingYamlText(preprocessingResultToYamlConfig(result));
      } else {
        const { yamlConfig, names, error } = await compileExperimentGraph(tab.nodes, tab.edges);
        if (yamlCompileRequestIdRef.current.get(tabId) !== nextRequestId) return;
        // Unlike fragment/preprocessing (which have their own shape-trace/
        // Apply-error surfaces already), Experiment had no visible signal at
        // all here before - a broken config (missing dataset, disconnected
        // model, ...) would compile "successfully" into something useless
        // and only fail once you clicked Train, or worse, deep inside
        // training with an opaque backend error.
        patchTab(tabId, {
          compileError: error ?? '',
          ...(error ? {} : { yamlDraft: experimentYamlText(yamlConfig, names) }),
        });
        return;
      }
      if (yamlCompileRequestIdRef.current.get(tabId) !== nextRequestId) return;
      if (yamlDraft !== null) patchTab(tabId, { yamlDraft });
    }
    void run();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeNodesKey, activeEdgesKey, activeTabId]);

  async function tryApplyYaml(tabId: string, text: string): Promise<void> {
    const tab = tabs.find((t) => t.id === tabId);
    if (!tab) return;
    try {
      if (tab.kind === 'fragment') {
        const { compiled, options } = await yamlTextToCompiledAsync(text, fragmentModels);
        // The YAML has no End block: a complete model stays complete.
        const complete = tab.nodes.some((node) => node.type === 'end');
        const graph = compiledToGraph(compiled, handleDeleteNode, { options, complete });
        // Fresh ids every reparse (same as the rest of the graph - editing
        // the YAML text rebuilds the canvas from scratch, it doesn't diff
        // against what was there) - so every fold found here starts
        // collapsed, same as it would opening a saved model fresh.
        const collapsedFoldIds = new Set(collectFoldGroups(graph.nodes).map((group) => group.foldId));
        patchTab(tabId, { nodes: graph.nodes, edges: graph.edges, dirty: true, collapsedFoldIds });
      } else if (tab.kind === 'preprocessing') {
        const graph = yamlTextToPreprocessingGraph(text, handleDeleteNode);
        patchTab(tabId, { nodes: graph.nodes, edges: graph.edges, dirty: true });
      } else {
        const parsed = await yamlTextToExperimentGraph(text, fragmentModels, preprocessingModels, handleDeleteNode);
        const graph = mergeParsedExperimentGraph(tab, parsed);
        patchTab(tabId, { nodes: graph.nodes, edges: graph.edges, dirty: true });
      }
      setYamlErrors((prev) => ({ ...prev, [tabId]: '' }));
    } catch (err) {
      setYamlErrors((prev) => ({ ...prev, [tabId]: err instanceof Error ? err.message : 'Invalid YAML' }));
    }
  }

  function handleYamlChange(text: string): void {
    patchTab(activeTabId, { yamlDraft: text });
    if (yamlParseTimerRef.current) clearTimeout(yamlParseTimerRef.current);
    const tabId = activeTabId;
    yamlParseTimerRef.current = setTimeout(() => void tryApplyYaml(tabId, text), 500);
  }

  function handleYamlFocus(): void {
    yamlFocusedRef.current = true;
  }

  function handleYamlBlur(): void {
    yamlFocusedRef.current = false;
    if (yamlParseTimerRef.current) {
      clearTimeout(yamlParseTimerRef.current);
      yamlParseTimerRef.current = null;
      void tryApplyYaml(activeTabId, activeTab.yamlDraft);
    }
  }

  return { yamlError: yamlErrors[activeTabId] ?? '', handleYamlChange, handleYamlFocus, handleYamlBlur };
}
