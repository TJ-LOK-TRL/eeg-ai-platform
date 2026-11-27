import type { CatalogParam } from './fragment';
import type { NestedCatalogEntry } from '../components/ParamsEditor';

// An encoder's params are its HParams fields; hparams names that class (null:
// the constructor takes the params next to specs).
export interface EncoderCatalogEntry extends NestedCatalogEntry {
  hparams: string | null;
}

// The parts of an experiment's classical model (see workers/experiment/
// catalog.py and experiment/classicalModel.ts): encoders, the feature steps
// PipelineClassifier runs before the classifier, classifiers, what its cv
// takes, and its own options.
export interface ClassicalCatalog {
  encoders: EncoderCatalogEntry[];
  steps: NestedCatalogEntry[];
  classifiers: NestedCatalogEntry[];
  search_splits: NestedCatalogEntry[];
  pipeline: CatalogParam[];
}
