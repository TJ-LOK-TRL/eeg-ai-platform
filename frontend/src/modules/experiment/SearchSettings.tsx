import type { CatalogParam } from '../../shared/api/fragment';
import { Dropdown } from '../../shared/components/Dropdown';
import { ParamsEditor, type NestedCatalogEntry } from '../../shared/components/ParamsEditor';
import { asClassSpec } from '../../shared/specYaml';

interface SearchSettingsProps {
  // The classifier's PipelineClassifier options (cv, refit, ...).
  pipeline: Record<string, unknown>;
  // Whether any step or classifier param has several values.
  searched: boolean;
  // What cv takes, and PipelineClassifier's own options (for their defaults).
  splits: NestedCatalogEntry[];
  pipelineParams: CatalogParam[];
  onChange: (pipeline: Record<string, unknown>) => void;
}

// The class a default like 'StratifiedFolds(n_splits=5, ...)' is an instance of.
function defaultClass(param: CatalogParam | undefined): string {
  return typeof param?.default === 'string' ? param.default.split('(')[0] : '';
}

// How the classical model's grid is searched - PipelineClassifier's cv and
// refit: within each outer fold, on its training data only, so the test fold
// never takes part in picking the values. Unset, the engine's defaults apply.
export function SearchSettings({ pipeline, searched, splits, pipelineParams, onChange }: SearchSettingsProps): JSX.Element {
  const cvParam = pipelineParams.find((param) => param.name === 'cv');
  const [splitClass, splitParams] = asClassSpec(pipeline.cv) ?? [defaultClass(cvParam), {}];
  const split = splits.find((entry) => entry.type === splitClass);
  const refit = pipeline.refit !== false;

  function set(name: string, value: unknown): void {
    const next = { ...pipeline, [name]: value };
    if (value === undefined) delete next[name];
    onChange(next);
  }

  return (
    <div className="search-settings">
      <strong className="search-settings__title">Hyperparameter search</strong>
      <p className="fragment-builder__message--muted">
        {searched
          ? "Picks the best grid values on each fold's training data only; the test fold is never used for it."
          : 'Used once a step or classifier parameter has several values (its "grid" toggle).'}
      </p>

      <label>
        Inner split (cv)
        <Dropdown
          value={splitClass}
          options={splits.map((entry) => ({ value: entry.type, label: entry.label }))}
          onChange={(next) => set('cv', { [next]: {} })}
        />
      </label>
      {pipeline.cv === undefined && cvParam && <p className="fragment-builder__message--muted">Engine default: {String(cvParam.default)}</p>}
      {split && split.params.length > 0 && (
        <ParamsEditor params={split.params} values={splitParams} onChange={(next) => set('cv', { [splitClass]: next })} />
      )}

      <div className="search-settings__toggle-row">
        <button
          type="button"
          className={refit ? 'param-toggle param-toggle--on' : 'param-toggle'}
          aria-pressed={refit}
          onClick={() => set('refit', refit ? false : undefined)}
        >
          <span className="param-toggle__thumb" />
        </button>
        <span>
          {refit
            ? 'Refit the chosen values on all the training data'
            : 'Keep the chosen model as fitted on the search split (one split only, e.g. when searching seeds)'}
        </span>
      </div>
    </div>
  );
}
