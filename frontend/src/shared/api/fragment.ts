import { apiClient } from './client';
import { createDetailCache } from './detailCache';
import type { TaskAccepted } from './tasks';

export interface FragmentContext {
  n_channels: number;
  n_times: number;
  n_classes: number;
  sfreq: number;
}

export interface FragmentRequest {
  // The model's raw {FragmentModel: {...}} spec (see fragment-builder/yamlSync.ts).
  yaml_config: Record<string, unknown>;
  context: FragmentContext;
}

type FragmentEndpoint = 'validate' | 'build' | 'shape-trace';

// Engine-side checks on a model spec, run by a worker - poll the
// returned task with pollTask (see ./tasks).
async function dispatchFragmentTask(endpoint: FragmentEndpoint, req: FragmentRequest): Promise<TaskAccepted> {
  const response = await apiClient.post<TaskAccepted>(`/api/fragments/${endpoint}`, req);
  return response.data;
}

export function validateFragment(req: FragmentRequest): Promise<TaskAccepted> {
  return dispatchFragmentTask('validate', req);
}

export function buildFragment(req: FragmentRequest): Promise<TaskAccepted> {
  return dispatchFragmentTask('build', req);
}

export function shapeTraceFragment(req: FragmentRequest): Promise<TaskAccepted> {
  return dispatchFragmentTask('shape-trace', req);
}

export interface CatalogParam {
  name: string;
  required: boolean;
  default: unknown;
  type_hint: string;
}

export interface CatalogBlockEntry {
  type: string;
  label: string;
  // The arguments that make the entry what it is, set once on a new block
  // and never edited: a torch layer is a LayerBlock with layer_cls '<Conv1d>'.
  fixed: Record<string, unknown>;
  params: CatalogParam[];
}

// What the options acting on a layer's weight pick from (see ParamsEditor).
export interface WeightOptionsCatalog {
  // An 'init': each torch.nn.init function, with its options.
  init_functions: Record<string, CatalogParam[]>;
  // A 'regularizer': each penalty on the weight (l1, l2), as an optional strength.
  regularizer: CatalogParam[];
}

export interface BlockCatalog extends WeightOptionsCatalog {
  // A layer with a weight also lists LayerBlock's own max_norm, init and regularizer.
  torch_layers: CatalogBlockEntry[];
  fragment_blocks: CatalogBlockEntry[];
  fuse_options: string[];
  // The whole model's options, next to its blocks (e.g. a default init).
  arch_options: CatalogParam[];
}

export interface SaveModelRequest {
  name: string;
  nodes: Record<string, unknown>[];
  edges: Record<string, unknown>[];
  context: FragmentContext;
  is_complete: boolean;
}

export interface ModelSummary {
  id: number;
  name: string;
  updated_at: string;
  is_complete: boolean;
}

export interface ModelDetail extends ModelSummary {
  nodes: Record<string, unknown>[];
  edges: Record<string, unknown>[];
  context: FragmentContext;
}

export async function listModels(): Promise<ModelSummary[]> {
  const response = await apiClient.get<ModelSummary[]>('/api/fragments/models');
  return response.data;
}

export async function getModel(id: number): Promise<ModelDetail> {
  const response = await apiClient.get<ModelDetail>(`/api/fragments/models/${id}`);
  return response.data;
}

// For compiles, which read a referenced model on every edit (see detailCache.ts).
// Opening a model to edit it uses getModel, always fresh.
const referencedModels = createDetailCache(getModel);
export const getReferencedModel = referencedModels.get;

export async function createModel(req: SaveModelRequest): Promise<ModelSummary> {
  const response = await apiClient.post<ModelSummary>('/api/fragments/models', req);
  return response.data;
}

export async function updateModel(id: number, req: SaveModelRequest): Promise<ModelSummary> {
  referencedModels.forget(id);
  const response = await apiClient.put<ModelSummary>(`/api/fragments/models/${id}`, req);
  return response.data;
}

export async function deleteModel(id: number): Promise<void> {
  referencedModels.forget(id);
  await apiClient.delete(`/api/fragments/models/${id}`);
}
