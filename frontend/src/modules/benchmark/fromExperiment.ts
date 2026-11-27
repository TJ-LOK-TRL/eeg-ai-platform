import { getExperimentModel } from '../../shared/api/experiment';
import { deserializeExperimentEdges, deserializeExperimentNodes } from '../experiment/graph';
import { compileExperimentGraph } from '../experiment/yamlSync';
import type { BenchmarkDatasetEntry, BenchmarkModelEntry, EntrySource, Resource, Spec } from './types';

// A benchmark entry is taken from a saved experiment as the Experiment page
// compiles it: its dataset with its preprocessing (epoching and pipeline),
// or its model. What the engine runs is that same spec.

export interface ExperimentSections {
  source: EntrySource;
  dataset: Pick<BenchmarkDatasetEntry, 'dataset' | 'preprocessing'>;
  model: Pick<BenchmarkModelEntry, 'model' | 'resource'>;
  datasetName: string;
}

export async function experimentSections(experimentId: number): Promise<ExperimentSections> {
  const detail = await getExperimentModel(experimentId);
  const nodes = deserializeExperimentNodes(detail.nodes, () => undefined);
  const result = await compileExperimentGraph(nodes, deserializeExperimentEdges(detail.edges));
  if (result.error) throw new Error(`"${detail.name}" does not compile: ${result.error}`);
  const config = result.yamlConfig;
  const dataset = config.dataset as Spec;
  return {
    source: { experimentId, experimentName: detail.name },
    dataset: { dataset, preprocessing: (config.preprocessing ?? {}) as Spec },
    model: { model: config.model as Spec, resource: resourceFor(config.model as Spec) },
    datasetName: Object.keys(dataset)[0] ?? detail.name,
  };
}

// A network trains on the GPU pool; anything else (a classical pipeline) on the CPU one.
function resourceFor(model: Spec): Resource {
  return 'NNWrapper' in model ? 'gpu' : 'cpu';
}
