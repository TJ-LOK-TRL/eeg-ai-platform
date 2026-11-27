import { ExperimentPalette } from '../experiment/ExperimentPalette';
import { Palette as FragmentPalette } from '../fragment-builder/Palette';
import { Palette as PreprocessingPalette } from '../preprocessing/Palette';
import type { BuilderTabKind } from './tabs';
import type { BuilderCatalogs } from './useBuilderCatalogs';

interface BuilderPaletteProps {
  kind: BuilderTabKind;
  catalogs: BuilderCatalogs;
  onNewTabOfKind: (kind: BuilderTabKind) => void;
}

// The left-hand palette for whichever kind the active tab is.
export function BuilderPalette({ kind, catalogs, onNewTabOfKind }: BuilderPaletteProps): JSX.Element {
  if (kind === 'fragment') {
    return (
      <FragmentPalette
        catalog={catalogs.fragmentCatalog}
        loading={catalogs.fragmentCatalogLoading}
        error={catalogs.fragmentCatalogError}
        savedModels={catalogs.fragmentModels}
      />
    );
  }
  if (kind === 'preprocessing') {
    return (
      <PreprocessingPalette
        catalog={catalogs.preprocessingCatalog}
        loading={catalogs.preprocessingCatalogLoading}
        error={catalogs.preprocessingCatalogError}
        savedModels={catalogs.preprocessingModels}
      />
    );
  }
  return (
    <ExperimentPalette
      completeModels={catalogs.completeFragmentModels}
      modelsLoading={catalogs.fragmentModelsLoading}
      modelsError={catalogs.fragmentModelsError}
      onNewModel={() => onNewTabOfKind('fragment')}
      datasets={catalogs.datasets}
      datasetsLoading={catalogs.datasetsLoading}
      datasetsError={catalogs.datasetsError}
      completePreprocessing={catalogs.completePreprocessingModels}
      preprocessingLoading={catalogs.preprocessingModelsLoading}
      preprocessingError={catalogs.preprocessingModelsError}
      onNewPreprocessing={() => onNewTabOfKind('preprocessing')}
      epochings={catalogs.preprocessingCatalog?.epochings ?? []}
      evaluators={catalogs.evaluators}
      evaluatorsLoading={catalogs.evaluatorsLoading}
      evaluatorsError={catalogs.evaluatorsError}
      classicalCatalog={catalogs.classicalCatalog}
      classicalLoading={catalogs.classicalLoading}
      classicalError={catalogs.classicalError}
    />
  );
}
