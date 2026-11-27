import { apiClient } from './client';
import type { CatalogParam } from './fragment';
import { pollTask, type TaskAccepted, type TaskStatus } from './tasks';

// Everything comes from the dataset class itself: the facts are the same
// constants the engine validates a config against (see workers/datasets/catalog.py).
export interface DatasetCatalogEntry {
  name: string;
  paradigm: string;
  subjects: number[] | null;
  sessions: (string | number)[];
  channels: Record<string, number>;
  classes: string[];
  sfreq: number | null;
  // Without the params that only shaped get_data(): an experiment reads the
  // recordings, and their work is done by its preprocessing - by what, here.
  params: CatalogParam[];
  moved_params: Record<string, string>;
}

// 'MotorImagery' -> 'Motor Imagery'.
export function paradigmLabel(paradigm: string): string {
  return paradigm.replace(/([a-z])([A-Z])/g, '$1 $2');
}

// The closed sets a dataset's constructor params accept, for ParamsEditor's
// pill pickers. Subject ids are not always 1..n, so they come from the class.
export function datasetParamChoices(entry: DatasetCatalogEntry): Record<string, (string | number)[]> {
  const choices: Record<string, (string | number)[]> = {};
  if (entry.subjects?.length) choices.subjects = entry.subjects;
  if (entry.sessions.length) choices.sessions = entry.sessions;
  if (entry.classes.length) choices.classes = entry.classes;
  return choices;
}

// Real signal statistics for whichever subjects were requested - see
// workers/datasets/analysis.py, which builds every field here directly out
// of src/analysis (PSD, relative band power, quality, channel correlation).
// Defaults to one representative subject when no explicit subject list is
// given (see getDatasetAnalysis) - never the *whole* dataset implicitly, so
// 'sample' is always explicit about exactly which subjects/session this is.
export interface DatasetAnalysis {
  dataset: string;
  sample: {
    subjects: number[];
    session: string | null;
    n_trials: number;
    n_channels: number;
    n_times: number;
    sfreq: number;
    channel_names: string[];
    class_names: string[];
  };
  quality: {
    n_bad_trials: number;
    n_bad_channels: number;
    class_counts: Record<string, number>;
    class_balance: number;
  };
  power_spectrum: {
    freqs: number[];
    per_class: Record<string, number[]>;
  };
  band_power: {
    bands: string[];
    overall: Record<string, number>;
    per_class: Record<string, Record<string, number>>;
  };
  // null when this sample has no captured pre-cue baseline to compare
  // against (a couple dataset classes default to no baseline even with the
  // full-trial window, and non-motor-imagery paradigms may have no cue
  // concept at all) - see workers/datasets/analysis.py's own guard.
  erds: {
    bands: string[];
    baseline_window: [number, number];
    active_window: [number, number];
    per_class: Record<string, Record<string, number>>;
  } | null;
  connectivity: {
    channel_names: string[];
    matrix: number[][];
  };
  spatial: {
    channel_names: string[];
    band: [number, number];
    power: number[];
  };
  entropy: {
    per_class: Record<string, number>;
  };
  // null when this dataset's electrode montage/get_raw() couldn't produce a
  // 2D layout (rare - see workers/datasets/analysis.py's own guard).
  topomap: TopomapSeries | null;
}

// The animated-topomap payload shape - see
// workers/datasets/analysis.py's _topomap_frames.
export interface TopomapSeries {
  channel_names: string[];
  positions: [number, number][];
  band: [number, number];
  t_starts: number[];
  t_ends: number[];
  per_class: Record<string, number[][]>; // label -> (n_frames, n_channels)
  combined: number[][]; // every trial regardless of class - (n_frames, n_channels)
}

// One (subject, time) grid of scalp topography values - see
// workers/datasets/analysis.py's topomap_grid, the data behind the
// dataset page's "export a subjects x times grid image" panel. Loads every
// requested subject for real (unlike DatasetAnalysis's single sample), so
// this is only ever fetched on explicit user request.
export interface DatasetTopomapGrid {
  dataset: string;
  channel_names: string[];
  positions: [number, number][];
  band: [number, number];
  class_name: string | null;
  subjects: number[];
  times: number[];
  // subject (as a string key) -> per-channel values, index-aligned with
  // `times` (values[subject][i] goes with times[i]) - never keyed by a
  // stringified time value (Python's str(0.0) is "0.0", JS's String(0) is
  // "0", so that mismatched and always looked empty - see topomap_grid's
  // own comment). null marks a (subject, time) pair with no data (e.g. a
  // requested time outside that subject's trial window).
  values: Record<string, Array<number[] | null>>;
}

// subjects=null loads this class's own first default subject (fast,
// cached separately from any explicit selection - see analysis.py's own
// cache key). An explicit list loads exactly those subjects, and every
// chart the dataset page renders reflects that same selection, not just
// the topomap.
export async function getDatasetAnalysis(name: string, subjects: number[] | null = null, forceRefresh = false): Promise<TaskAccepted> {
  const params: Record<string, unknown> = {};
  if (subjects !== null) params.subjects = subjects;
  if (forceRefresh) params.force_refresh = true;
  const response = await apiClient.get<TaskAccepted>(`/api/datasets/${encodeURIComponent(name)}/analysis`, {
    params,
    paramsSerializer: { indexes: null }, // subjects=1&subjects=2, not subjects[]=1&subjects[]=2 - matches FastAPI's repeated-query-param List[int] parsing
  });
  return response.data;
}

// A real MOABB load-and-analyze pass runs 15-60s (dominated by loading the
// subject's raw data, not the analysis itself - see analysis.py) - a much
// longer budget than a catalog fetch's, which only ever waits on the
// already-loaded, hand-curated catalog metadata.
export function pollDatasetAnalysis(taskId: string): Promise<TaskStatus<DatasetAnalysis>> {
  return pollTask<DatasetAnalysis>(taskId, { timeoutMs: 120_000 });
}

export async function getDatasetTopomapGrid(
  name: string,
  subjects: number[],
  times: number[],
  className: string | null,
): Promise<TaskAccepted> {
  const response = await apiClient.post<TaskAccepted>(`/api/datasets/${encodeURIComponent(name)}/topomap-grid`, {
    subjects,
    times,
    class_name: className,
  });
  return response.data;
}

// Loads every requested subject for real - can legitimately take minutes
// for a large subject list (see topomap_grid's own doc comment).
export function pollDatasetTopomapGrid(taskId: string): Promise<TaskStatus<DatasetTopomapGrid>> {
  return pollTask<DatasetTopomapGrid>(taskId, { timeoutMs: 600_000 });
}
