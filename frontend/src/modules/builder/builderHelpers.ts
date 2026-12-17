import type { BlockCatalog, CatalogParam } from '../../shared/api/fragment';
import type { PreprocessingCatalog } from '../../shared/api/preprocessing';
import type { ExperimentDragPayload } from '../experiment/ExperimentPalette';
import type { PaletteDragPayload } from '../fragment-builder/Palette';
import type { FragmentBlockSpec } from '../fragment-builder/types';
import type { PreprocessingDragPayload } from '../preprocessing/Palette';
import { DEFAULT_CONTEXT } from './tabs';

// The engine resolves '$name' params against exactly these 4 keys (see
// FragmentContext / ObjectBuilder in the engine) - derived from
// DEFAULT_CONTEXT rather than hardcoded so the two can't drift apart.
export const CONTEXT_VARIABLE_NAMES: string[] = Object.keys(DEFAULT_CONTEXT);

export type AnyDragPayload = PaletteDragPayload | PreprocessingDragPayload | ExperimentDragPayload;

export function findBlockCatalogParams(
  kind: 'fragment' | 'preprocessing',
  block: FragmentBlockSpec,
  fragmentCatalog: BlockCatalog | null,
  preprocessingCatalog: PreprocessingCatalog | null,
): CatalogParam[] | undefined {
  if (kind === 'fragment') {
    if (block.type === 'LayerBlock') {
      // Every torch layer shares the same generic 'LayerBlock' type - the
      // actual layer class lives in params.layer_cls ('<Conv1d>'), which
      // is what the catalog's torch_layers entries are fixed on too.
      // Matching on `type` alone (as fragment_blocks do) would always hit
      // whichever torch layer happens to sort first.
      const layerCls = block.params.layer_cls;
      return fragmentCatalog?.torch_layers.find((candidate) => candidate.fixed.layer_cls === layerCls)?.params;
    }
    const entry = fragmentCatalog?.fragment_blocks.find((candidate) => candidate.type === block.type);
    return entry?.params;
  }
  const entry = [
    ...(preprocessingCatalog?.recording_steps ?? []),
    ...(preprocessingCatalog?.preprocessors ?? []),
    ...(preprocessingCatalog?.augmentations ?? []),
  ].find((candidate) => candidate.type === block.type);
  return entry?.params;
}
