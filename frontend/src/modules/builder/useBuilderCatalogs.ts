import { useEffect, useMemo, useState } from 'react';

import type { ClassicalCatalog } from '../../shared/api/classical';
import type { DatasetCatalogEntry } from '../../shared/api/dataset';
import type { EvaluatorCatalogEntry } from '../../shared/api/evaluation';
import { listModels, type BlockCatalog, type ModelSummary } from '../../shared/api/fragment';
import { listPreprocessingModels, type PreprocessingCatalog, type PreprocessingModelSummary } from '../../shared/api/preprocessing';
import type { TrainerCatalog } from '../../shared/api/trainer';
import { useCatalog } from '../../shared/useCatalog';
import type { BuilderTabKind } from './tabs';

export interface BuilderCatalogs {
  // fragment
  fragmentCatalog: BlockCatalog | null;
  fragmentCatalogLoading: boolean;
  fragmentCatalogError: string;
  // preprocessing
  preprocessingCatalog: PreprocessingCatalog | null;
  preprocessingCatalogLoading: boolean;
  preprocessingCatalogError: string;
  // Saved models - one list per kind, shared by every palette that shows
  // them (the experiment palette only offers the complete ones), so a save
  // in any tab refreshes all of them at once.
  fragmentModels: ModelSummary[];
  fragmentModelsLoading: boolean;
  fragmentModelsError: string;
  completeFragmentModels: ModelSummary[];
  preprocessingModels: PreprocessingModelSummary[];
  preprocessingModelsLoading: boolean;
  preprocessingModelsError: string;
  completePreprocessingModels: PreprocessingModelSummary[];
  // experiment
  datasets: DatasetCatalogEntry[];
  datasetsLoading: boolean;
  datasetsError: string;
  evaluators: EvaluatorCatalogEntry[];
  evaluatorsLoading: boolean;
  evaluatorsError: string;
  trainerCatalog: TrainerCatalog | null;
  classicalCatalog: ClassicalCatalog | null;
  classicalLoading: boolean;
  classicalError: string;

  refreshFragmentModels: () => Promise<void>;
  refreshPreprocessingModels: () => Promise<void>;
  refreshModelsForKind: (kind: BuilderTabKind) => void;
}

// Every catalog and saved-model list the Builder's 3 tab kinds draw from.
// All of them load unconditionally on mount, regardless of which tab is
// active first - the whole point of one canvas is that switching to any
// kind's tab is instant, never a first-visit loading flicker for that
// domain's palette.
// Stable empty lists while a catalog loads, so consumers' memos don't rerun.
const NO_DATASETS: DatasetCatalogEntry[] = [];
const NO_EVALUATORS: EvaluatorCatalogEntry[] = [];

export function useBuilderCatalogs(): BuilderCatalogs {
  const fragmentCatalog = useCatalog('blocks');
  const preprocessingCatalog = useCatalog('preprocessing');
  const datasetCatalog = useCatalog('datasets');
  const evaluationCatalog = useCatalog('evaluation');
  const trainerCatalog = useCatalog('trainer');
  const classicalCatalog = useCatalog('classical');


  const [fragmentModels, setFragmentModels] = useState<ModelSummary[]>([]);
  const [fragmentModelsLoading, setFragmentModelsLoading] = useState<boolean>(true);
  const [fragmentModelsError, setFragmentModelsError] = useState<string>('');
  const completeFragmentModels = useMemo(() => fragmentModels.filter((m) => m.is_complete), [fragmentModels]);

  const [preprocessingModels, setPreprocessingModels] = useState<PreprocessingModelSummary[]>([]);
  const [preprocessingModelsLoading, setPreprocessingModelsLoading] = useState<boolean>(true);
  const [preprocessingModelsError, setPreprocessingModelsError] = useState<string>('');
  const completePreprocessingModels = useMemo(() => preprocessingModels.filter((m) => m.is_complete), [preprocessingModels]);


  // A failed refresh keeps whatever list was already loaded - only the
  // error changes, so a palette never empties out over a transient failure.
  async function refreshFragmentModels(): Promise<void> {
    try {
      setFragmentModels(await listModels());
      setFragmentModelsError('');
    } catch (err) {
      setFragmentModelsError(err instanceof Error ? err.message : 'Failed to load models');
    } finally {
      setFragmentModelsLoading(false);
    }
  }

  async function refreshPreprocessingModels(): Promise<void> {
    try {
      setPreprocessingModels(await listPreprocessingModels());
      setPreprocessingModelsError('');
    } catch (err) {
      setPreprocessingModelsError(err instanceof Error ? err.message : 'Failed to load preprocessing pipelines');
    } finally {
      setPreprocessingModelsLoading(false);
    }
  }

  // Experiments aren't listed in any palette (Open fetches them fresh), so
  // saving one has nothing to refresh here.
  function refreshModelsForKind(kind: BuilderTabKind): void {
    if (kind === 'fragment') void refreshFragmentModels();
    else if (kind === 'preprocessing') void refreshPreprocessingModels();
  }

  // Re-fetched whenever the window regains focus too, so a model saved from
  // another browser tab shows up without a reload.
  useEffect(() => {
    function refreshAllModels(): void {
      void refreshFragmentModels();
      void refreshPreprocessingModels();
    }
    refreshAllModels();
    window.addEventListener('focus', refreshAllModels);
    return () => window.removeEventListener('focus', refreshAllModels);
  }, []);

  return {
    fragmentCatalog: fragmentCatalog.data,
    fragmentCatalogLoading: fragmentCatalog.loading,
    fragmentCatalogError: fragmentCatalog.error,
    preprocessingCatalog: preprocessingCatalog.data,
    preprocessingCatalogLoading: preprocessingCatalog.loading,
    preprocessingCatalogError: preprocessingCatalog.error,
    fragmentModels,
    fragmentModelsLoading,
    fragmentModelsError,
    completeFragmentModels,
    preprocessingModels,
    preprocessingModelsLoading,
    preprocessingModelsError,
    completePreprocessingModels,
    datasets: datasetCatalog.data ?? NO_DATASETS,
    datasetsLoading: datasetCatalog.loading,
    datasetsError: datasetCatalog.error,
    evaluators: evaluationCatalog.data?.evaluators ?? NO_EVALUATORS,
    evaluatorsLoading: evaluationCatalog.loading,
    evaluatorsError: evaluationCatalog.error,
    // The Trainer node's params editor just falls back to an empty reference list.
    trainerCatalog: trainerCatalog.data,
    classicalCatalog: classicalCatalog.data,
    classicalLoading: classicalCatalog.loading,
    classicalError: classicalCatalog.error,
    refreshFragmentModels,
    refreshPreprocessingModels,
    refreshModelsForKind,
  };
}
