import { createExperimentModel, deleteExperimentModel, listExperimentModels, updateExperimentModel } from '../../shared/api/experiment';
import type { SaveModelRequest } from '../../shared/api/fragment';
import { createModel, deleteModel, listModels, updateModel } from '../../shared/api/fragment';
import { createPreprocessingModel, deletePreprocessingModel, listPreprocessingModels, updatePreprocessingModel } from '../../shared/api/preprocessing';
import { serializeExperimentEdges, serializeExperimentNodes } from '../experiment/graph';
import { compileGraphAsync, serializeEdges, serializeNodes } from '../fragment-builder/graph';
import { compilePreprocessingGraph, serializePreprocessingNodes } from '../preprocessing/graph';
import type { BuilderTab, BuilderTabKind } from './tabs';

// Builds the right create/update payload for whichever kind this tab is,
// and dispatches to that domain's own API module - the only place the 3
// domains' distinct save-payload shapes (context+is_complete for fragment,
// is_complete for preprocessing, neither for experiment) need reconciling.
export async function saveTab(tab: BuilderTab, mode: 'create' | { updateId: number }): Promise<{ id: number }> {
  if (tab.kind === 'fragment') {
    const { isComplete } = await compileGraphAsync(tab.nodes, tab.edges);
    const payload: SaveModelRequest = {
      name: tab.name,
      nodes: serializeNodes(tab.nodes),
      edges: serializeEdges(tab.edges),
      context: tab.context,
      is_complete: isComplete,
    };
    return mode === 'create' ? createModel(payload) : updateModel(mode.updateId, payload);
  }
  if (tab.kind === 'preprocessing') {
    const result = await compilePreprocessingGraph(tab.nodes, tab.edges);
    const payload = {
      name: tab.name,
      nodes: serializePreprocessingNodes(tab.nodes),
      edges: serializeEdges(tab.edges),
      is_complete: result.isComplete,
    };
    return mode === 'create' ? createPreprocessingModel(payload) : updatePreprocessingModel(mode.updateId, payload);
  }
  const payload = { name: tab.name, nodes: serializeExperimentNodes(tab.nodes), edges: serializeExperimentEdges(tab.edges) };
  return mode === 'create' ? createExperimentModel(payload) : updateExperimentModel(mode.updateId, payload);
}

export async function deleteTabModel(tab: BuilderTab, id: number): Promise<void> {
  if (tab.kind === 'fragment') return deleteModel(id);
  if (tab.kind === 'preprocessing') return deletePreprocessingModel(id);
  return deleteExperimentModel(id);
}

export function fetchModelsForKind(kind: BuilderTabKind): Promise<{ id: number; name: string }[]> {
  if (kind === 'fragment') return listModels();
  if (kind === 'preprocessing') return listPreprocessingModels();
  return listExperimentModels();
}
