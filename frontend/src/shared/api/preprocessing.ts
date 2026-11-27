import { apiClient } from './client';
import { createDetailCache } from './detailCache';
import type { CatalogParam } from './fragment';

export interface PreprocessingCatalogEntry {
  type: string;
  label: string;
  params: CatalogParam[];
}

// The steps the engine's PreprocessingYamlLoader accepts, by where they can go:
// recording steps and preprocessors on the continuous recordings, one
// epoching step to cut the trials, preprocessors on the trials, preprocessors
// and augmentations on each train/test split.
export interface PreprocessingCatalog {
  recording_steps: PreprocessingCatalogEntry[];
  epochings: PreprocessingCatalogEntry[];
  preprocessors: PreprocessingCatalogEntry[];
  augmentations: PreprocessingCatalogEntry[];
}

export interface SavePreprocessingModelRequest {
  name: string;
  nodes: Record<string, unknown>[];
  edges: Record<string, unknown>[];
  is_complete: boolean;
}

export interface PreprocessingModelSummary {
  id: number;
  name: string;
  updated_at: string;
  is_complete: boolean;
}

export interface PreprocessingModelDetail extends PreprocessingModelSummary {
  nodes: Record<string, unknown>[];
  edges: Record<string, unknown>[];
}

export async function listPreprocessingModels(): Promise<PreprocessingModelSummary[]> {
  const response = await apiClient.get<PreprocessingModelSummary[]>('/api/preprocessing/pipelines');
  return response.data;
}

export async function getPreprocessingModel(id: number): Promise<PreprocessingModelDetail> {
  const response = await apiClient.get<PreprocessingModelDetail>(`/api/preprocessing/pipelines/${id}`);
  return response.data;
}

// For compiles, which read a referenced pipeline on every edit (see detailCache.ts).
const referencedPipelines = createDetailCache(getPreprocessingModel);
export const getReferencedPreprocessingModel = referencedPipelines.get;

export async function createPreprocessingModel(req: SavePreprocessingModelRequest): Promise<PreprocessingModelSummary> {
  const response = await apiClient.post<PreprocessingModelSummary>('/api/preprocessing/pipelines', req);
  return response.data;
}

export async function updatePreprocessingModel(id: number, req: SavePreprocessingModelRequest): Promise<PreprocessingModelSummary> {
  referencedPipelines.forget(id);
  const response = await apiClient.put<PreprocessingModelSummary>(`/api/preprocessing/pipelines/${id}`, req);
  return response.data;
}

export async function deletePreprocessingModel(id: number): Promise<void> {
  referencedPipelines.forget(id);
  await apiClient.delete(`/api/preprocessing/pipelines/${id}`);
}
