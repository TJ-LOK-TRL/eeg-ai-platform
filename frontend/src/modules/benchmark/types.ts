// A benchmark is the engine's benchmark YAML (src/benchmark/yaml_loader.py):
// every dataset against every model under one evaluation. Its entries hold
// the engine's own sections as they are - a dataset with its preprocessing,
// a model as a raw spec - plus the page's id and the saved experiment the
// entry was taken from, if any.

export type Spec = Record<string, unknown>;

export function makeBenchmarkId(prefix: string): string {
  return `${prefix}-${Math.random().toString(36).slice(2, 10)}`;
}

// The saved experiment an entry was taken from, to take it again after the experiment changes.
export interface EntrySource {
  experimentId: number;
  experimentName: string;
}

export interface BenchmarkDatasetEntry {
  id: string;
  // How results and the other entries refer to it; unique within the benchmark.
  name: string;
  // {DatasetClass: {params}}
  dataset: Spec;
  // As an experiment's: {trials: {on_recordings?, epoching, on_trials?}, split?}
  preprocessing: Spec;
  source: EntrySource | null;
}

export type Resource = 'cpu' | 'gpu';

export interface BenchmarkModelEntry {
  id: string;
  name: string;
  // A raw spec of any model, e.g. {NNWrapper: {...}} or {EncoderClassifierWrapper: {...}}.
  model: Spec;
  // The pool it runs in when the benchmark runs in parallel.
  resource: Resource;
  // Steps appended to each dataset's split for this model, e.g. a crop to its input size.
  split: Spec[];
  // The dataset names it runs on; null for all of them.
  datasets: string[] | null;
  source: EntrySource | null;
}

// Mirrors src/benchmark/parallel_config.py's ParallelConfig. Optional in the
// engine (an absent 'parallel:' key means the sequential runner) -
// `enabled: false` is this page's way of saying "omit the section".
export interface ParallelConfigState {
  enabled: boolean;
  gpuIds: number[]; // empty = auto-detect via torch.cuda.device_count()
  cpuWorkers: number;
}

export const DEFAULT_PARALLEL_CONFIG: ParallelConfigState = {
  enabled: false,
  gpuIds: [],
  cpuWorkers: 1,
};

// Shared by yamlSync.ts (the YAML mirror) and BenchmarkPage.tsx (the saved
// record) - both want the engine-field-named shape, null when disabled.
export function parallelToRecord(parallel: ParallelConfigState): Record<string, unknown> | null {
  return parallel.enabled ? { gpu_ids: parallel.gpuIds, cpu_workers: parallel.cpuWorkers } : null;
}

export function recordToParallel(raw: Record<string, unknown> | null | undefined): ParallelConfigState {
  if (!raw || typeof raw !== 'object') return DEFAULT_PARALLEL_CONFIG;
  return {
    enabled: true,
    gpuIds: Array.isArray(raw.gpu_ids) ? raw.gpu_ids.filter((id): id is number => typeof id === 'number') : [],
    cpuWorkers: typeof raw.cpu_workers === 'number' ? raw.cpu_workers : DEFAULT_PARALLEL_CONFIG.cpuWorkers,
  };
}

export interface BenchmarkState {
  id: number | null;
  name: string;
  // {EvaluatorClass: {params}}, or null before one is chosen.
  evaluation: Spec | null;
  datasets: BenchmarkDatasetEntry[];
  models: BenchmarkModelEntry[];
  seeds: number[];
  outputDir: string;
  skipErrors: boolean;
  verbose: number;
  parallel: ParallelConfigState;
}

export function makeBlankBenchmark(): BenchmarkState {
  return {
    id: null,
    name: 'Untitled benchmark',
    evaluation: null,
    datasets: [],
    models: [],
    seeds: [42],
    outputDir: 'reports/benchmark',
    skipErrors: true,
    verbose: 1,
    parallel: DEFAULT_PARALLEL_CONFIG,
  };
}

// A name not yet taken by `entries`: `base`, else `base (2)`, `base (3)`, ...
export function uniqueName(base: string, entries: { name: string }[]): string {
  const taken = new Set(entries.map((entry) => entry.name));
  if (!taken.has(base)) return base;
  let n = 2;
  while (taken.has(`${base} (${n})`)) n += 1;
  return `${base} (${n})`;
}
