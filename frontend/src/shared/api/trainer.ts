import type { CatalogParam } from './fragment';

export interface CallbackCatalogEntry {
  // Its registered name (the benchmark's trainer form keys callbacks by it).
  type: string;
  label: string;
  // Its class (a raw TrainerConfig lists callbacks as {ClassName: {kwargs}}).
  class_name: string;
  params: CatalogParam[];
}

export interface TrainerCatalog {
  params: CatalogParam[];
  callbacks: CallbackCatalogEntry[];
  // Per optimizer / scheduler name: the kwargs it accepts, i.e. what
  // optimizer_kwargs / scheduler_kwargs can hold once it is chosen.
  optimizers: Record<string, CatalogParam[]>;
  schedulers: Record<string, CatalogParam[]>;
  // What chooses one param_group_overrides entry's parameters (match, ndim,
  // module; at least one), and per optimizer name what the entry can set for them.
  param_group_selectors: CatalogParam[];
  param_group_options: Record<string, CatalogParam[]>;
  // How an NNWrapper trains: one run (SingleRun) or several (RetrainOnValidation),
  // their TrainerConfig fields (the Trainer node's config is the first) and
  // their other options.
  procedures: TrainingProcedureEntry[];
  // What may adapt the trained network to the test trials (BatchNormOnTest, ...).
  test_time: TestTimeEntry[];
}

export interface TrainingProcedureEntry {
  type: string;
  label: string;
  config_fields: string[];
  needs_validation: boolean;
  params: CatalogParam[];
}

export interface TestTimeEntry {
  type: string;
  label: string;
  params: CatalogParam[];
}
