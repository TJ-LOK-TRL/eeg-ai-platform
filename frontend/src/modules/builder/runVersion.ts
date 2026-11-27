import type { ModelSummary } from '../../shared/api/fragment';
import type { RunConfig } from '../../shared/api/runs';
import { specYamlText } from '../../shared/specYaml';
import { deserializeExperimentEdges, deserializeExperimentNodes, ensureStartNode } from '../experiment/graph';
import { compileExperimentGraph, yamlTextToExperimentGraph } from '../experiment/yamlSync';
import { makeBlankExperimentTab, type ExperimentBuilderTab } from './tabs';

// What a run ran, as a new unsaved experiment tab (History, "open what this
// run ran"): the canvas graph the run was compiled from, or, for a run that
// kept only its YAML, the graph read back from it. Saving the tab creates a
// new experiment under its name; the experiment the run came from is
// untouched. The graph's linked models (the network, the preprocessing
// pipeline) are saved models, read as they are now: if one has changed since
// the run, the tab compiles to something other than what ran, and
// fromRun.differs says so.
export async function experimentTabFromRun(
  run: RunConfig,
  savedModels: ModelSummary[],
  onDelete: (id: string) => void,
): Promise<ExperimentBuilderTab> {
  const yamlText: string = specYamlText(run.yaml_config);
  const graph = run.graph
    ? ensureStartNode(deserializeExperimentNodes(run.graph.nodes, onDelete), deserializeExperimentEdges(run.graph.edges))
    : await yamlTextToExperimentGraph(yamlText, savedModels, onDelete);
  const { yamlConfig, error } = await compileExperimentGraph(graph.nodes, graph.edges);
  return {
    ...makeBlankExperimentTab(`${run.name} (run ${run.id})`),
    nodes: graph.nodes,
    edges: graph.edges,
    fromRun: { runId: run.id, yamlText, differs: error !== null || !sameSpec(yamlConfig, run.yaml_config) },
  };
}

// Equal as JSON, whatever the order of each mapping's keys.
function sameSpec(a: unknown, b: unknown): boolean {
  return JSON.stringify(canonical(a)) === JSON.stringify(canonical(b));
}

function canonical(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonical);
  if (value !== null && typeof value === 'object') {
    const record = value as Record<string, unknown>;
    return Object.fromEntries(Object.keys(record).sort().map((key) => [key, canonical(record[key])]));
  }
  return value;
}
