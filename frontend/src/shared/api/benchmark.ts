import { apiClient } from './client';
// ── Saved benchmark configs (CRUD) ──────────────────────────────────────────

export interface SaveBenchmarkRequest {
  name: string;
  datasets: Record<string, unknown>[];
  models: Record<string, unknown>[];
  evaluation: Record<string, unknown>;
  seeds: number[];
  output_dir: string;
  skip_errors: boolean;
  verbose: number;
  // null = sequential (the engine's own default when 'parallel:' is absent
  // from the YAML) - see src/benchmark/parallel_config.py.
  parallel: Record<string, unknown> | null;
}

export interface BenchmarkSummary {
  id: number;
  name: string;
  updated_at: string;
}

export interface BenchmarkDetail extends BenchmarkSummary {
  datasets: Record<string, unknown>[];
  models: Record<string, unknown>[];
  evaluation: Record<string, unknown>;
  seeds: number[];
  output_dir: string;
  skip_errors: boolean;
  verbose: number;
  parallel: Record<string, unknown> | null;
}

export async function listBenchmarkConfigs(): Promise<BenchmarkSummary[]> {
  const response = await apiClient.get<BenchmarkSummary[]>('/api/benchmarks');
  return response.data;
}

export async function getBenchmarkConfig(id: number): Promise<BenchmarkDetail> {
  const response = await apiClient.get<BenchmarkDetail>(`/api/benchmarks/${id}`);
  return response.data;
}

export async function createBenchmarkConfig(req: SaveBenchmarkRequest): Promise<BenchmarkSummary> {
  const response = await apiClient.post<BenchmarkSummary>('/api/benchmarks', req);
  return response.data;
}

export async function updateBenchmarkConfig(id: number, req: SaveBenchmarkRequest): Promise<BenchmarkSummary> {
  const response = await apiClient.put<BenchmarkSummary>(`/api/benchmarks/${id}`, req);
  return response.data;
}

export async function deleteBenchmarkConfig(id: number): Promise<void> {
  await apiClient.delete(`/api/benchmarks/${id}`);
}

// ── Live progress + results ──────────────────────────────────────────────────
//
// Mirrors src/benchmark/callbacks.py's six BenchmarkCallback hooks (see
// workers/benchmark/progress.py, which publishes one of these per hook) -
// there is no per-epoch event here the way Experiment's training progress
// has one, since a benchmark's unit of work is a whole (dataset, model,
// seed) combination, not a training step within one. Fetched/streamed
// through ./runs, like every run's progress.

export interface BenchmarkStartEvent {
  type: 'benchmark_start';
  total: number;
}

export interface DatasetStartEvent {
  type: 'dataset_start';
  dataset: string;
}

export interface CombinationStartEvent {
  type: 'combination_start';
  dataset: string;
  model: string;
  seed: number;
}

export interface CombinationEndEvent {
  type: 'combination_end';
  dataset: string;
  model: string;
  seed: number;
  failed: boolean;
  error: string | null;
  accuracy_mean: number | null;
  accuracy_std: number | null;
}

export interface DatasetEndEvent {
  type: 'dataset_end';
  dataset: string;
}

export type BenchmarkProgressEvent =
  | BenchmarkStartEvent
  | DatasetStartEvent
  | CombinationStartEvent
  | CombinationEndEvent
  | DatasetEndEvent
  | { type: 'loading' }
  | { type: 'done' }
  | { type: 'error'; message: string }
  // Sent the moment the run is cancelled, before its worker stops it.
  | { type: 'cancelled' };

export interface BenchmarkCombinationResult {
  dataset_name: string;
  model_name: string;
  eval_method: string;
  seed: number;
  error: string | null;
  accuracy_mean: number | null;
  accuracy_std: number | null;
}
