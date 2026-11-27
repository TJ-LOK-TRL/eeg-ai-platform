import type { CatalogParam } from './fragment';

export interface EvaluatorCatalogEntry {
  type: string;
  label: string;
  params: CatalogParam[];
}

export interface EvaluationCatalog {
  evaluators: EvaluatorCatalogEntry[];
}
