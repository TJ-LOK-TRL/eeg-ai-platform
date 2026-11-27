import { apiClient } from './client';

// Every slow, worker-side operation (catalogs, shape traces, dataset
// analyses, ...) starts a task and returns its id right away; its outcome is
// then read from the one task endpoint, by polling.

export interface TaskAccepted {
  task_id: string;
}

export type TaskState = 'PENDING' | 'STARTED' | 'SUCCESS' | 'FAILURE' | 'RETRY' | 'REVOKED';

export interface TaskStatus<TResult = Record<string, unknown>> {
  task_id: string;
  status: TaskState;
  result: TResult | null;
  error: string | null;
  traceback: string | null;
}

const FINISHED_STATES: ReadonlySet<TaskState> = new Set<TaskState>(['SUCCESS', 'FAILURE', 'REVOKED']);

export async function getTaskStatus<TResult>(taskId: string, signal?: AbortSignal): Promise<TaskStatus<TResult>> {
  const response = await apiClient.get<TaskStatus<TResult>>(`/api/tasks/${taskId}`, { signal });
  return response.data;
}

export interface PollOptions {
  intervalMs?: number;
  // How long to wait before giving up - null waits indefinitely. Defaults to 30s.
  timeoutMs?: number | null;
  signal?: AbortSignal;
}

// Polls a task until it finishes (succeeded, failed or revoked).
export async function pollTask<TResult>(taskId: string, options: PollOptions = {}): Promise<TaskStatus<TResult>> {
  const intervalMs: number = options.intervalMs ?? 500;
  const timeoutMs: number | null = options.timeoutMs === undefined ? 30_000 : options.timeoutMs;
  const deadline: number = timeoutMs === null ? Number.POSITIVE_INFINITY : Date.now() + timeoutMs;

  for (;;) {
    if (options.signal?.aborted) {
      throw new DOMException('Polling aborted', 'AbortError');
    }
    const status = await getTaskStatus<TResult>(taskId, options.signal);
    if (FINISHED_STATES.has(status.status)) {
      return status;
    }
    if (Date.now() > deadline) {
      throw new Error(`Timed out waiting for task ${taskId}`);
    }
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
}
