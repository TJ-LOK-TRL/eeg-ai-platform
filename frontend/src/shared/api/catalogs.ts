import type { ClassicalCatalog } from './classical';
import { apiClient } from './client';
import type { DatasetCatalogEntry } from './dataset';
import type { EvaluationCatalog } from './evaluation';
import type { BlockCatalog } from './fragment';
import type { PreprocessingCatalog } from './preprocessing';
import { pollTask, type TaskAccepted, type TaskStatus } from './tasks';
import type { TrainerCatalog } from './trainer';

// What the engine offers (blocks, preprocessors, datasets, ...), introspected
// by a worker - the same for every user. Keyed by catalog name so each
// fetch is typed with exactly the shape that catalog returns.
export interface Catalogs {
  blocks: BlockCatalog;
  preprocessing: PreprocessingCatalog;
  evaluation: EvaluationCatalog;
  trainer: TrainerCatalog;
  datasets: DatasetCatalogEntry[];
  classical: ClassicalCatalog;
}

export type CatalogName = keyof Catalogs;

export async function fetchCatalog<TName extends CatalogName>(name: TName, timeoutMs: number = 20_000): Promise<TaskStatus<Catalogs[TName]>> {
  const response = await apiClient.get<TaskAccepted>(`/api/catalogs/${name}`);
  return pollTask<Catalogs[TName]>(response.data.task_id, { timeoutMs });
}
