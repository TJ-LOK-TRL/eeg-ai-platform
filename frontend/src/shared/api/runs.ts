import axios from 'axios';

import { apiClient, wsUrl } from './client';

// A run is one execution of an experiment or a benchmark on the GPU queue.
// Its status is tracked by the backend from what the worker reports (and
// from its heartbeat stopping, if the worker dies), so it's always current
// - nothing here has to "check on" a run for its status to be right.

export type RunKind = 'experiment' | 'benchmark';

export type RunStatus = 'queued' | 'running' | 'done' | 'error' | 'cancelled' | 'interrupted';

const FINISHED_STATUSES: ReadonlySet<RunStatus> = new Set<RunStatus>(['done', 'error', 'cancelled', 'interrupted']);

export function isRunFinished(status: RunStatus): boolean {
  return FINISHED_STATUSES.has(status);
}

export interface RunSummary {
  id: number;
  task_id: string;
  kind: RunKind;
  name: string;
  status: RunStatus;
  // What it was launched from, if saved - null once that was deleted.
  experiment_id: number | null;
  benchmark_id: number | null;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  accuracy_summary: string | null;
  // Whether the run kept what it ran (runs started before that was kept did not).
  has_config: boolean;
}

export interface RunDetail<TResult> extends RunSummary {
  results: TResult[] | null;
}

export interface RunStarted {
  run_id: number;
  task_id: string;
}

// An experiment's canvas graph, as an experiment saves it.
export interface RunGraph {
  nodes: Record<string, unknown>[];
  edges: Record<string, unknown>[];
}

// What a run ran: the spec its worker received and, for an experiment, the
// canvas graph that spec was compiled from.
export interface RunConfig {
  id: number;
  kind: RunKind;
  name: string;
  yaml_config: Record<string, unknown>;
  graph: RunGraph | null;
}

export type StartRunRequest =
  | { kind: 'experiment'; name: string; yaml_config: Record<string, unknown>; experiment_id: number | null; graph: RunGraph }
  | { kind: 'benchmark'; name: string; yaml_config: Record<string, unknown>; benchmark_id: number | null };

// Rejected with 422 and the config's issues (see configIssuesOf) when the
// engine finds errors in it - nothing is queued then.
export async function startRun(req: StartRunRequest): Promise<RunStarted> {
  const response = await apiClient.post<RunStarted>('/api/runs', req);
  return response.data;
}

// One problem the engine found in a run config.
export interface ConfigIssue {
  // Where in the config, e.g. 'dataset.BCICompIV2a.subjects[1]'; '' for the whole config.
  path: string;
  message: string;
  severity: 'error' | 'warning';
  // A stable id: missing_section, unknown_class, invalid_value, ...
  code: string;
}

export interface ValidationReport {
  // True when no issue is an error - warnings never block a run.
  ok: boolean;
  issues: ConfigIssue[];
}

// The engine's own check of a config, without running anything.
export async function validateRunConfig(kind: RunKind, yamlConfig: Record<string, unknown>, signal?: AbortSignal): Promise<ValidationReport> {
  const response = await apiClient.post<ValidationReport>('/api/runs/validate', { kind, yaml_config: yamlConfig }, { signal });
  return response.data;
}

// The issues a start rejected for an invalid config carries, else null.
export function configIssuesOf(err: unknown): ConfigIssue[] | null {
  if (!axios.isAxiosError(err) || err.response?.status !== 422) return null;
  const issues: unknown = err.response.data?.issues;
  return Array.isArray(issues) ? (issues as ConfigIssue[]) : null;
}

export async function listRuns(kind: RunKind): Promise<RunSummary[]> {
  const response = await apiClient.get<RunSummary[]>('/api/runs', { params: { kind } });
  return response.data;
}

export async function getRun<TResult>(id: number, signal?: AbortSignal): Promise<RunDetail<TResult>> {
  const response = await apiClient.get<RunDetail<TResult>>(`/api/runs/${id}`, { signal });
  return response.data;
}

// 404 for a run started before runs kept what they ran (has_config false).
export async function getRunConfig(id: number): Promise<RunConfig> {
  const response = await apiClient.get<RunConfig>(`/api/runs/${id}/config`);
  return response.data;
}

export async function deleteRun(id: number): Promise<void> {
  await apiClient.delete(`/api/runs/${id}`);
}

export async function cancelRun(id: number): Promise<RunSummary> {
  const response = await apiClient.post<RunSummary>(`/api/runs/${id}/cancel`);
  return response.data;
}

// Live progress events already published - backfill for a popup opened mid-run.
export async function getRunProgress<TEvent>(id: number): Promise<TEvent[]> {
  const response = await apiClient.get<TEvent[]>(`/api/runs/${id}/progress`);
  return response.data;
}

export function runProgressWebSocketUrl(id: number): string {
  return wsUrl(`/api/runs/${id}/progress/ws`);
}

// Resolves once the run has finished, however it finished. No timeout - a
// run can legitimately take hours; it only stops early via `signal`.
export async function waitForRun<TResult>(
  id: number,
  options: { intervalMs?: number; signal?: AbortSignal } = {},
): Promise<RunDetail<TResult>> {
  const intervalMs: number = options.intervalMs ?? 2000;
  for (;;) {
    if (options.signal?.aborted) {
      throw new DOMException('Waiting aborted', 'AbortError');
    }
    const run = await getRun<TResult>(id, options.signal);
    if (isRunFinished(run.status)) {
      return run;
    }
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
}
