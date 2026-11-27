import * as YAML from 'yaml';

import { ENGINE_YAML_OPTIONS } from '../../shared/engineYaml';
import { asClassSpec } from '../../shared/specYaml';
import {
  makeBenchmarkId,
  makeBlankBenchmark,
  parallelToRecord,
  recordToParallel,
  type BenchmarkDatasetEntry,
  type BenchmarkModelEntry,
  type BenchmarkState,
  type Resource,
  type Spec,
} from './types';

// The page's state is the benchmark YAML plus what only the page keeps (each
// entry's id and source experiment), so the two convert field by field.

// ── State -> YAML ────────────────────────────────────────────────────────────

export function benchmarkStateToYamlConfig(state: BenchmarkState): Record<string, unknown> {
  const out: Record<string, unknown> = {
    name: state.name,
    output_dir: state.outputDir,
    seeds: state.seeds,
    skip_errors: state.skipErrors,
    verbose: state.verbose,
  };
  // An absent 'parallel:' is how the engine spells the sequential runner.
  const parallel = parallelToRecord(state.parallel);
  if (parallel !== null) out.parallel = parallel;
  if (state.evaluation !== null) out.evaluation = state.evaluation;
  out.datasets = state.datasets.map((entry) => ({ name: entry.name, dataset: entry.dataset, preprocessing: entry.preprocessing }));
  out.models = state.models.map(modelToYaml);
  return out;
}

function modelToYaml(entry: BenchmarkModelEntry): Record<string, unknown> {
  return {
    name: entry.name,
    resource: entry.resource,
    model: entry.model,
    ...(entry.split.length > 0 ? { split: entry.split } : {}),
    ...(entry.datasets !== null ? { datasets: entry.datasets } : {}),
  };
}

export function benchmarkYamlText(config: Record<string, unknown>): string {
  return YAML.stringify(config, ENGINE_YAML_OPTIONS);
}

// ── YAML -> state ────────────────────────────────────────────────────────────

// An entry keeps its id and source when the YAML still names it, so editing
// the YAML text doesn't detach entries from their experiments.
export function yamlTextToBenchmarkState(text: string, previous: BenchmarkState): BenchmarkState {
  const raw: unknown = YAML.parse(text);
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) throw new Error('A benchmark is a mapping of sections.');
  const parsed = raw as Record<string, unknown>;
  const blank = makeBlankBenchmark();
  const datasets = listOf(parsed.datasets, 'datasets').map((item, index) => datasetFromYaml(item, index, previous.datasets));
  const models = listOf(parsed.models, 'models').map((item, index) => modelFromYaml(item, index, previous.models));
  if (parsed.evaluation !== undefined && asClassSpec(parsed.evaluation) === null) {
    throw new Error('evaluation must be one {EvaluatorClass: {params}}.');
  }
  return {
    id: previous.id,
    name: typeof parsed.name === 'string' ? parsed.name : blank.name,
    evaluation: parsed.evaluation === undefined ? null : (parsed.evaluation as Spec),
    datasets,
    models,
    seeds: Array.isArray(parsed.seeds) ? parsed.seeds.filter((seed): seed is number => typeof seed === 'number') : blank.seeds,
    outputDir: typeof parsed.output_dir === 'string' ? parsed.output_dir : blank.outputDir,
    skipErrors: typeof parsed.skip_errors === 'boolean' ? parsed.skip_errors : blank.skipErrors,
    verbose: typeof parsed.verbose === 'number' ? parsed.verbose : blank.verbose,
    parallel: recordToParallel(parsed.parallel as Record<string, unknown> | null | undefined),
  };
}

function listOf(value: unknown, section: string): Record<string, unknown>[] {
  if (value === undefined || value === null) return [];
  if (!Array.isArray(value) || value.some((item) => item === null || typeof item !== 'object' || Array.isArray(item))) {
    throw new Error(`${section} must be a list of mappings.`);
  }
  return value as Record<string, unknown>[];
}

function entryName(item: Record<string, unknown>, section: string, index: number): string {
  if (typeof item.name !== 'string' || item.name === '') throw new Error(`${section}[${index}] needs a name.`);
  return item.name;
}

function asSpec(value: unknown, where: string): Spec {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) throw new Error(`${where} must be a mapping.`);
  return value as Spec;
}

function datasetFromYaml(item: Record<string, unknown>, index: number, previous: BenchmarkDatasetEntry[]): BenchmarkDatasetEntry {
  const name = entryName(item, 'datasets', index);
  const known = previous.find((entry) => entry.name === name);
  return {
    id: known?.id ?? makeBenchmarkId('ds'),
    name,
    dataset: asSpec(item.dataset, `datasets[${index}].dataset`),
    preprocessing: asSpec(item.preprocessing ?? {}, `datasets[${index}].preprocessing`),
    source: known?.source ?? null,
  };
}

function resourceOf(value: unknown, index: number): Resource {
  if (value === undefined) return 'cpu'; // the engine's default
  if (value === 'cpu' || value === 'gpu') return value;
  throw new Error(`models[${index}].resource must be cpu or gpu.`);
}

function modelFromYaml(item: Record<string, unknown>, index: number, previous: BenchmarkModelEntry[]): BenchmarkModelEntry {
  const name = entryName(item, 'models', index);
  const known = previous.find((entry) => entry.name === name);
  const split = item.split === undefined ? [] : item.split;
  if (!Array.isArray(split)) throw new Error(`models[${index}].split must be a list of steps.`);
  const datasets = item.datasets === undefined || item.datasets === null ? null : item.datasets;
  if (datasets !== null && (!Array.isArray(datasets) || datasets.some((dataset) => typeof dataset !== 'string'))) {
    throw new Error(`models[${index}].datasets must be a list of dataset names.`);
  }
  return {
    id: known?.id ?? makeBenchmarkId('model'),
    name,
    model: asSpec(item.model, `models[${index}].model`),
    resource: resourceOf(item.resource, index),
    split: split as Spec[],
    datasets: datasets as string[] | null,
    source: known?.source ?? null,
  };
}
