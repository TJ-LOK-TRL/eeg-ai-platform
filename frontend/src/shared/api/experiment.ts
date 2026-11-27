import { apiClient } from './client';

export interface EpochProgressEvent {
  type: 'epoch';
  // Strictly increasing across the whole run, unlike 'epoch' which restarts
  // at 1 for every subject/fold - safe to use as a chart x-axis.
  step: number;
  epoch: number;
  n_epochs: number;
  train_loss: number | null;
  train_acc: number | null;
  val_loss: number | null;
  val_acc: number | null;
}

export interface SubjectStartEvent {
  type: 'subject_start';
  subject_id: number;
  subject_index: number;
  n_subjects: number;
}

export interface SubjectEndEvent {
  type: 'subject_end';
  subject_id: number;
  accuracy: number;
}

// Live progress events of an experiment run (see workers/experiment/progress.py),
// fetched/streamed through ./runs.
export type TrainingProgressEvent =
  | EpochProgressEvent
  | SubjectStartEvent
  | SubjectEndEvent
  | { type: 'loading' }
  | { type: 'done' }
  | { type: 'error'; message: string }
  | { type: 'cancelled' };

// What a model reports about one fold's fit - for a searched classical
// model, the values its inner search chose and their inner score.
export interface FoldFitInfo {
  chosen?: Record<string, unknown>;
  inner_score?: number;
}

export interface FoldResult {
  fold: number;
  accuracy: number;
  fit_info: FoldFitInfo;
}

export interface SubjectResult {
  subject_id: number;
  y_true: (number | string)[];
  y_pred: (number | string)[];
  accuracy: number;
  // Only when the model reports something per fold (e.g. a grid search).
  folds?: FoldResult[];
}

export interface EvaluationMetrics {
  accuracy: number;
  balanced_accuracy: number;
  f1_macro: number;
  f1_weighted: number;
  f1_per_class: Record<string, number>;
  kappa: number;
  mcc: number;
  confusion_matrix: number[][];
  classes: (number | string)[];
}

export interface EvaluationResultData {
  evaluation: string;
  split_type: string;
  accuracy_mean: number;
  accuracy_std: number;
  per_subject: Record<string, number>;
  per_subject_results: Record<string, SubjectResult>;
  metrics: EvaluationMetrics | null;
  random_state: number | null;
}

export interface SaveExperimentModelRequest {
  name: string;
  nodes: Record<string, unknown>[];
  edges: Record<string, unknown>[];
}

export interface ExperimentModelSummary {
  id: number;
  name: string;
  updated_at: string;
}

export interface ExperimentModelDetail extends ExperimentModelSummary {
  nodes: Record<string, unknown>[];
  edges: Record<string, unknown>[];
}

export async function listExperimentModels(): Promise<ExperimentModelSummary[]> {
  const response = await apiClient.get<ExperimentModelSummary[]>('/api/experiments');
  return response.data;
}

export async function getExperimentModel(id: number): Promise<ExperimentModelDetail> {
  const response = await apiClient.get<ExperimentModelDetail>(`/api/experiments/${id}`);
  return response.data;
}

export async function createExperimentModel(req: SaveExperimentModelRequest): Promise<ExperimentModelSummary> {
  const response = await apiClient.post<ExperimentModelSummary>('/api/experiments', req);
  return response.data;
}

export async function updateExperimentModel(id: number, req: SaveExperimentModelRequest): Promise<ExperimentModelSummary> {
  const response = await apiClient.put<ExperimentModelSummary>(`/api/experiments/${id}`, req);
  return response.data;
}

export async function deleteExperimentModel(id: number): Promise<void> {
  await apiClient.delete(`/api/experiments/${id}`);
}
