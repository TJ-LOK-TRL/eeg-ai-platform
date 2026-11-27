import { useEffect, useMemo, useState } from 'react';

import { locateExperimentIssue, type LocatedExperimentIssue } from '../experiment/configIssues';
import { compileExperimentGraph } from '../experiment/yamlSync';
import { useConfigValidation, type ConfigValidation } from '../runs/useConfigValidation';
import type { SpecSource } from '../../shared/specYaml';
import type { BuilderTab } from './tabs';

interface CompiledExperiment {
  tabId: string;
  config: Record<string, unknown>;
  sources: SpecSource[];
}

export interface ExperimentValidation {
  validation: ConfigValidation;
  // Each issue pinned to the node (and parameter) it came from, where possible.
  issues: LocatedExperimentIssue[];
}

// The engine's live check of the active tab, when it is an experiment: the
// graph is compiled whenever its structure changes, and the compiled config
// validated. A graph that doesn't compile isn't sent - the toolbar already
// shows why.
export function useExperimentValidation(tab: BuilderTab, nodesKey: string, edgesKey: string): ExperimentValidation {
  const [compiled, setCompiled] = useState<CompiledExperiment | null>(null);

  useEffect(() => {
    if (tab.kind !== 'experiment') {
      setCompiled(null);
      return;
    }
    let stale = false;
    compileExperimentGraph(tab.nodes, tab.edges)
      .then(({ yamlConfig, sources, error }) => {
        if (!stale) setCompiled(error ? null : { tabId: tab.id, config: yamlConfig, sources });
      })
      .catch(() => {
        if (!stale) setCompiled(null);
      });
    return () => {
      stale = true;
    };
    // Recompiles off the graph's structural signatures (see BuilderPage), not
    // the raw arrays, so ReactFlow's measurement churn can't retrigger it.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tab.id, tab.kind, nodesKey, edgesKey]);

  const current: CompiledExperiment | null = compiled?.tabId === tab.id ? compiled : null;
  const validation: ConfigValidation = useConfigValidation('experiment', current?.config ?? null);
  const issues: LocatedExperimentIssue[] = useMemo(
    () => (current ? validation.issues.map((issue) => locateExperimentIssue(issue, current.sources)) : []),
    [validation.issues, current],
  );
  return { validation, issues };
}
