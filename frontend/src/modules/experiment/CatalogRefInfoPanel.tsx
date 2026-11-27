import type { CatalogParam } from '../../shared/api/fragment';
import type { ClassicalCatalog } from '../../shared/api/classical';
import type { TrainerCatalog } from '../../shared/api/trainer';
import type { IssueTargets } from '../../shared/configIssues';
import { ParamsPanel } from '../../shared/components/ParamsPanel';
import { splitGridValues } from './classicalSearch';
import { SearchSettings } from './SearchSettings';
import { TrainingSettings } from './TrainingSettings';
import type { CatalogRefSpec } from './types';

interface CatalogRefInfoPanelProps {
  spec: CatalogRefSpec;
  // Read-only reference info rendered above the params editor - each kind
  // (dataset, evaluator) has a differently-shaped catalog entry to pull this
  // from, so the caller renders it; only the stateful editing mechanics
  // below are actually shared.
  facts: JSX.Element | null;
  // When provided, the params editor defaults to per-param inputs (dropdowns/
  // pill-pickers/number fields, built from each param's type_hint) with a
  // toggle back to raw JSON - omit for kinds that don't have a catalog
  // params list to build inputs from yet, which keeps the JSON-only
  // behavior exactly as before.
  catalogParams?: CatalogParam[];
  choiceOverrides?: Record<string, (string | number)[]>;
  // Trainer-only: its structured fields' catalogs (callbacks, optimizer/scheduler kwargs, ...).
  trainerCatalog?: TrainerCatalog;
  // Steps and classifier: params can take several values to search (kept in
  // spec.grid). With search, the classifier also edits how the classical
  // model's grid is searched (spec.pipeline); searched says whether it has one.
  searchable?: boolean;
  search?: { searched: boolean; catalog: ClassicalCatalog };
  issues?: IssueTargets;
  onChange: (updated: CatalogRefSpec) => void;
  onClose: () => void;
}

export function CatalogRefInfoPanel({
  spec,
  facts,
  catalogParams,
  choiceOverrides,
  trainerCatalog,
  searchable = false,
  search,
  issues,
  onChange,
  onClose,
}: CatalogRefInfoPanelProps): JSX.Element {
  // A searchable node is edited as one set of values - a param with several
  // values is its grid - and split back on every change.
  const gridded = searchable && catalogParams !== undefined;
  const values = gridded ? { ...spec.params, ...spec.grid } : spec.params;

  function handleValuesChange(next: Record<string, unknown>): void {
    if (!gridded) {
      onChange({ ...spec, params: next });
      return;
    }
    const { params, grid } = splitGridValues(next, catalogParams);
    const { grid: _previous, ...rest } = spec;
    onChange({ ...rest, params, ...(Object.keys(grid).length > 0 ? { grid } : {}) });
  }

  return (
    <ParamsPanel
      resetKey={spec.id}
      title={spec.displayName}
      facts={facts ?? (catalogParams === undefined ? <p className="fragment-builder__message">No catalog metadata available.</p> : null)}
      extraFields={
        spec.className === 'TrainerConfig' && trainerCatalog ? (
          <TrainingSettings
            procedure={spec.procedure}
            testTime={spec.testTime}
            catalog={trainerCatalog}
            onChange={({ procedure, testTime }) => {
              const { procedure: _procedure, testTime: _testTime, ...rest } = spec;
              onChange({ ...rest, ...(procedure ? { procedure } : {}), ...(testTime ? { testTime } : {}) });
            }}
          />
        ) : search ? (
          <SearchSettings
            pipeline={spec.pipeline ?? {}}
            searched={search.searched}
            splits={search.catalog.search_splits}
            pipelineParams={search.catalog.pipeline}
            onChange={(pipeline) => {
              const { pipeline: _previous, ...rest } = spec;
              onChange({ ...rest, ...(Object.keys(pipeline).length > 0 ? { pipeline } : {}) });
            }}
          />
        ) : null
      }
      catalogParams={catalogParams}
      values={values}
      choiceOverrides={choiceOverrides}
      trainerCatalog={trainerCatalog}
      callbacksAsList
      gridSearch={gridded}
      gridRanges={gridded}
      issues={issues}
      onValuesChange={handleValuesChange}
      onClose={onClose}
    />
  );
}
