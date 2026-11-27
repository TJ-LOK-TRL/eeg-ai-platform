import { useEffect } from 'react';

import type { CatalogParam, WeightOptionsCatalog } from '../api/fragment';
import type { ConfigIssue } from '../api/runs';
import type { CallbackCatalogEntry, TrainerCatalog } from '../api/trainer';
import { formatList, parseNumberList, splitCommaList } from '../commaList';
import { firstGridValue, formatGridRange, isGridRange, parseGridRange, type GridValues } from '../paramGrid';
import { parseTypeHint, type ParsedParamType } from '../paramTypeHint';
import { Dropdown } from './Dropdown';
import { IssueList } from './IssueList';
import { ParsedTextInput } from './ParsedTextInput';

// Structurally the same shape as fragment/preprocessing catalog entries
// ({type, label, params}) - kept local rather than imported from a specific
// domain's api module, since this editor doesn't otherwise care where a
// nested catalog came from.
export interface NestedCatalogEntry {
  type: string;
  label: string;
  params: CatalogParam[];
}

interface ParamsEditorProps {
  params: CatalogParam[];
  values: Record<string, unknown>;
  onChange: (next: Record<string, unknown>) => void;
  // The engine's validation issues for each param, by name - shown under it,
  // or at the top for a name with no row (a param the constructor doesn't have).
  issues?: Record<string, ConfigIssue[]>;
  // Per-param override for the choice list a Literal-like control offers -
  // e.g. 'subjects' isn't a Literal type (it's Sequence[int]), but the
  // dataset's own subject ids are just as much a closed set as a real
  // Literal, and get the exact same pill-picker UI (see datasetParamChoices).
  choiceOverrides?: Record<string, (string | number)[]>;
  // Fragment context field names (n_classes, n_channels, ...) that a numeric
  // param can bind to instead of a literal number, using the engine's own
  // '$name' YAML syntax (see ObjectBuilder._resolve_value in the engine) -
  // omit outside the Model Editor, where there's no context to bind to.
  contextVariables?: string[];
  // The Trainer's structured fields - omit everywhere else. 'callbacks' is a
  // dict of {registered_name: {kwargs}} (the benchmark's trainer form), or
  // with callbacksAsList the raw TrainerConfig's list of {ClassName: {kwargs}};
  // optimizer_kwargs / scheduler_kwargs hold the kwargs of whichever
  // optimizer / scheduler is chosen, and param_group_overrides is a list of
  // {match: regex, ...options} - none of them a scalar/list/Literal the
  // generic controls below can represent.
  trainerCatalog?: TrainerCatalog;
  callbacksAsList?: boolean;
  // What the options acting on a layer's weight pick from: 'init' (a layer's
  // or a whole model's weight initialisation) and 'regularizer'. Omit where
  // there are no such params.
  weightOptions?: WeightOptionsCatalog;
  // Benchmark classifier/encoder params only: lets a scalar param hold a
  // list of candidate values instead of one fixed value - the benchmark's
  // own YAML loader (build_param_grid) already treats every classifier
  // param as a sklearn GridSearchCV grid, wrapping a bare value in a
  // single-item list under the hood, so a real list here is just writing
  // that grid out explicitly instead of leaving it implicit.
  gridSearch?: boolean;
  // With gridSearch: a grid may also be a range, typed 'range(0, 2000)'
  // (the experiment writes it out as a list; the benchmark's grid has none).
  gridRanges?: boolean;
}

function isContextRef(value: unknown): value is string {
  return typeof value === 'string' && value.startsWith('$');
}

// The engine's '=...' expressions: arithmetic over the context variables,
// e.g. '=floor($sfreq * 0.1)' (see the engine's ObjectBuilder).
function isExpression(value: unknown): value is string {
  return typeof value === 'string' && value.startsWith('=');
}

function formatDefault(value: unknown): string {
  if (value === null || value === undefined) return 'none';
  if (Array.isArray(value)) return `[${value.join(', ')}]`;
  return String(value);
}

function coerceScalar(base: ParsedParamType['base'], raw: string): unknown {
  if (base === 'float' || base === 'int') {
    const num = Number(raw);
    return Number.isNaN(num) ? raw : num;
  }
  return raw;
}

// Grid-search candidate lists (gridSearch=true) routinely mix null, string
// enum values, and numbers in the very same param (e.g. LDA's shrinkage:
// null | 'auto' | a float) - the param's own declared base type describes
// only one of those, so it can't drive coercion here. Each comma-separated
// token is parsed on its own instead, and null gets an explicit textual
// form so it survives the trip through a plain text input instead of
// silently disappearing the way Array.prototype.join renders it as ''.
function formatGridToken(value: unknown): string {
  if (value === null || value === undefined) return 'null';
  return String(value);
}

// undefined until the text is valid JSON (see ParsedTextInput).
function parseJson(text: string): unknown {
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return undefined;
  }
}

function parseGridToken(raw: string): unknown {
  if (raw === 'null') return null;
  if (raw === 'true') return true;
  if (raw === 'false') return false;
  if (raw !== '' && !Number.isNaN(Number(raw))) return Number(raw);
  return raw;
}

// Many block/layer constructors have no type annotations at all (unlike the
// rigorously-typed dataset classes), so their type_hint resolves to 'Any' ->
// parsed.base 'unknown'. Rather than forcing those into a raw JSON snippet
// (which makes every plain string param need explicit "quotes" to edit),
// infer a sensible control from the actual default/current value's JS type.
function inferRuntimeBase(value: unknown): 'str' | 'int' | 'float' | 'bool' | null {
  if (typeof value === 'string') return 'str';
  if (typeof value === 'boolean') return 'bool';
  if (typeof value === 'number') return Number.isInteger(value) ? 'int' : 'float';
  return null;
}

function defaultSeed(parsed: ParsedParamType, fallback: unknown): unknown {
  if (fallback !== null && fallback !== undefined) return fallback;
  if (parsed.isList) return [];
  if (parsed.base === 'bool') return false;
  if (parsed.base === 'float' || parsed.base === 'int') return 0;
  return '';
}

export function ParamsEditor({
  params,
  values,
  onChange,
  issues,
  choiceOverrides,
  contextVariables,
  trainerCatalog,
  callbacksAsList = false,
  weightOptions,
  gridSearch,
  gridRanges,
}: ParamsEditorProps): JSX.Element {
  // Required params have no meaningful default to fall back to display-only
  // - the moment the editor shows them, they need to actually be present in
  // the outgoing payload, not just visually pre-filled.
  useEffect(() => {
    const missing = params.filter((param) => param.required && !Object.prototype.hasOwnProperty.call(values, param.name));
    if (missing.length === 0) return;
    const seeded = { ...values };
    for (const param of missing) {
      seeded[param.name] = defaultSeed(parseTypeHint(param.type_hint), param.default);
    }
    onChange(seeded);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [params]);

  function setParam(name: string, value: unknown): void {
    onChange({ ...values, [name]: value });
  }

  // The value a selector param (e.g. 'optimizer') currently has, or its default.
  function chosen(selector: string): string {
    const value = values[selector] ?? params.find((param) => param.name === selector)?.default;
    return typeof value === 'string' ? value : '';
  }

  // A param whose value is structured (not a scalar, list or Literal) and
  // gets its own editor, when the caller supplied what that editor needs.
  function structuredControl(name: string, value: unknown): JSX.Element | null {
    // Nothing chosen means no such param at all: the engine rejects an empty one.
    const setOrReset = (next: unknown): void => (next === null ? resetParam(name) : setParam(name, next));
    if (name === 'init' && weightOptions) {
      return <InitControl functions={weightOptions.init_functions} value={value} contextVariables={contextVariables} onChange={setOrReset} />;
    }
    if (name === 'regularizer' && weightOptions) {
      return <RegularizerControl params={weightOptions.regularizer} value={value} contextVariables={contextVariables} onChange={setOrReset} />;
    }
    if (!trainerCatalog) return null;
    const set = (next: unknown): void => setParam(name, next);
    if (name === 'callbacks') {
      return callbacksAsList ? (
        <CallbackSpecListEditor catalog={trainerCatalog.callbacks} value={value} onChange={set} />
      ) : (
        <CallbackListEditor catalog={trainerCatalog.callbacks} value={value} onChange={set} />
      );
    }
    if (name === 'optimizer_kwargs') return <KwargsEditor params={trainerCatalog.optimizers[chosen('optimizer')] ?? []} value={value} onChange={set} />;
    if (name === 'scheduler_kwargs') return <KwargsEditor params={trainerCatalog.schedulers[chosen('scheduler')] ?? []} value={value} onChange={set} />;
    if (name === 'param_group_overrides') {
      return (
        <ParamGroupsEditor
          selectors={trainerCatalog.param_group_selectors}
          options={trainerCatalog.param_group_options[chosen('optimizer')] ?? []}
          value={value}
          onChange={set}
        />
      );
    }
    return null;
  }

  function resetParam(name: string): void {
    const next = { ...values };
    delete next[name];
    onChange(next);
  }

  const unplacedIssues: ConfigIssue[] = Object.entries(issues ?? {})
    .filter(([name]) => !params.some((param) => param.name === name))
    .flatMap(([, paramIssues]) => paramIssues);

  return (
    <div className="params-editor">
      <IssueList issues={unplacedIssues} />
      {params.map((param) => {
        const parsed = parseTypeHint(param.type_hint);
        const choices = choiceOverrides?.[param.name] ?? parsed.choices;
        const isOverridden = Object.prototype.hasOwnProperty.call(values, param.name);
        const value = isOverridden ? values[param.name] : defaultSeed(parsed, param.default);
        const paramIssues = issues?.[param.name] ?? [];
        const rowClass = paramIssues.length === 0
          ? 'param-row'
          : `param-row param-row--${paramIssues.some((issue) => issue.severity === 'error') ? 'error' : 'warning'}`;

        return (
          <div key={param.name} className={rowClass}>
            <div className="param-row__header">
              <span className="param-row__name">
                {param.name}
                {param.required && (
                  <span className="param-row__asterisk" title="Required">
                    *
                  </span>
                )}
              </span>
              {!param.required && <span className="param-row__optional">optional</span>}
              {!param.required && isOverridden && (
                <button type="button" className="param-row__reset" onClick={() => resetParam(param.name)} title={`Reset to default: ${formatDefault(param.default)}`}>
                  reset
                </button>
              )}
            </div>
            <div
              className={isOverridden ? 'param-row__control' : 'param-row__control param-row__control--default'}
              title={isOverridden ? undefined : `Showing default: ${formatDefault(param.default)} (not yet saved - edit to override)`}
            >
              {structuredControl(param.name, value) ?? (
                <ParamControl
                  parsed={parsed}
                  choices={choices}
                  value={value}
                  onChange={(next) => setParam(param.name, next)}
                  contextVariables={contextVariables}
                  gridSearch={gridSearch}
                  gridRanges={gridRanges}
                />
              )}
            </div>
            <IssueList issues={paramIssues} />
          </div>
        );
      })}
    </div>
  );
}

function ParamControl({
  parsed,
  choices,
  value,
  onChange,
  contextVariables,
  gridSearch,
  gridRanges,
}: {
  parsed: ParsedParamType;
  choices: (string | number)[] | null;
  value: unknown;
  onChange: (value: unknown) => void;
  contextVariables?: string[];
  gridSearch?: boolean;
  gridRanges?: boolean;
}): JSX.Element {
  // A closed set of choices (a real Literal, or a caller-supplied override
  // like a dataset's subject ids) always gets the pill-picker treatment,
  // regardless of whether the underlying Python type is literally
  // typing.Literal.
  if (choices !== null) {
    if (parsed.isList) {
      const current = Array.isArray(value) ? value : [];
      return (
        <div className="param-row__pills">
          {choices.map((choice) => {
            const selected = current.includes(choice);
            return (
              <button
                key={choice}
                type="button"
                className={selected ? 'param-pill param-pill--selected' : 'param-pill'}
                onClick={() => onChange(selected ? current.filter((v) => v !== choice) : [...current, choice])}
              >
                {choice}
              </button>
            );
          })}
        </div>
      );
    }
    return (
      <Dropdown
        value={value === null || value === undefined ? '' : String(value)}
        options={[
          ...(parsed.isOptional ? [{ value: '', label: '(none)' }] : []),
          ...choices.map((choice) => ({ value: String(choice), label: String(choice) })),
        ]}
        onChange={(next) => onChange(next === '' ? null : coerceScalar(parsed.base, next))}
      />
    );
  }

  if (parsed.isList && parsed.base !== 'unknown') {
    // No known choices - a free-form list (e.g. channel names) is edited as
    // a plain comma-separated line rather than inventing a full chip/tag
    // widget for a case with no closed set to validate against anyway.
    const numeric = parsed.base === 'float' || parsed.base === 'int';
    return (
      <ParsedTextInput<unknown>
        value={value}
        format={formatList}
        parse={numeric ? parseNumberList : splitCommaList}
        onChange={onChange}
        placeholder="comma-separated"
      />
    );
  }

  const effectiveBase = parsed.base === 'unknown' ? (inferRuntimeBase(value) ?? parsed.base) : parsed.base;

  // Benchmark classifier/encoder params only (gridSearch=true) - the
  // benchmark's own build_param_grid() already treats every such param as a
  // sklearn GridSearchCV grid, wrapping a bare value in a single-item list
  // under the hood - toggling to "grid" just writes that list explicitly.
  if (gridSearch && (effectiveBase === 'float' || effectiveBase === 'int' || effectiveBase === 'str')) {
    if (Array.isArray(value) || (gridRanges && isGridRange(value))) {
      const grid = value as GridValues;
      return (
        <div className="param-row__numeric-with-var">
          <ParsedTextInput<GridValues>
            value={grid}
            format={(current) => (isGridRange(current) ? formatGridRange(current) : current.map(formatGridToken).join(', '))}
            // A range being typed emits nothing until it's complete.
            parse={(text) => (gridRanges && /^\s*range/.test(text) ? (parseGridRange(text) ?? undefined) : splitCommaList(text).map(parseGridToken))}
            onChange={onChange}
            placeholder={gridRanges ? 'comma-separated, or range(start, stop, step)' : 'comma-separated grid'}
          />
          <button
            type="button"
            className="param-row__var-toggle param-row__var-toggle--active"
            title="Grid active - click to use a single value instead"
            onClick={() => onChange(firstGridValue(grid) ?? (effectiveBase === 'str' ? '' : 0))}
          >
            grid
          </button>
        </div>
      );
    }
    return (
      <div className="param-row__numeric-with-var">
        {effectiveBase === 'str' ? (
          <input
            type="text"
            className="param-row__input"
            value={value === null || value === undefined ? '' : String(value)}
            onChange={(event) => onChange(event.target.value)}
          />
        ) : (
          <input
            type="number"
            className="param-row__input"
            step={effectiveBase === 'float' ? 'any' : 1}
            value={value === null || value === undefined ? '' : String(value)}
            onChange={(event) => onChange(coerceScalar(effectiveBase, event.target.value))}
          />
        )}
        <button
          type="button"
          className="param-row__var-toggle"
          title="Sweep a grid of values instead of a single one"
          onClick={() => onChange(value === null || value === undefined ? [] : [value])}
        >
          grid
        </button>
      </div>
    );
  }

  if (effectiveBase === 'bool') {
    const on = value === true;
    return (
      <button type="button" className={on ? 'param-toggle param-toggle--on' : 'param-toggle'} onClick={() => onChange(!on)} aria-pressed={on}>
        <span className="param-toggle__thumb" />
      </button>
    );
  }

  if (effectiveBase === 'float' || effectiveBase === 'int') {
    if (contextVariables && contextVariables.length > 0) {
      return <ContextNumberControl base={effectiveBase} value={value} contextVariables={contextVariables} onChange={onChange} />;
    }
    return (
      <input
        type="number"
        className="param-row__input"
        step={effectiveBase === 'float' ? 'any' : 1}
        value={value === null || value === undefined ? '' : String(value)}
        onChange={(event) => onChange(coerceScalar(effectiveBase, event.target.value))}
      />
    );
  }

  if (effectiveBase === 'str') {
    return (
      <input
        type="text"
        className="param-row__input"
        value={value === null || value === undefined ? '' : String(value)}
        onChange={(event) => onChange(event.target.value)}
      />
    );
  }

  // Genuinely unknown type with no inferable runtime shape (e.g. the value
  // is null/undefined with no default to go on, or an object) - fall back
  // to a raw JSON snippet for just this one param rather than blocking the
  // whole editor on it.
  return (
    <ParsedTextInput<unknown>
      value={value}
      format={(json) => (json === undefined ? '' : JSON.stringify(json))}
      parse={parseJson}
      onChange={onChange}
      placeholder="JSON value"
    />
  );
}

// The Trainer's 'callbacks' param, and anything else shaped as a closed
// catalog of "class + its own params" entries collected into one dict (not
// a list - the engine keys callbacks by their registered name, which also
// naturally forbids duplicates of the same callback type). Each active
// entry gets its own nested ParamsEditor for that class's params; adding
// picks from whichever catalog entries aren't already active.
function CallbackListEditor({
  catalog,
  value,
  onChange,
}: {
  catalog: NestedCatalogEntry[];
  value: unknown;
  onChange: (value: Record<string, Record<string, unknown>>) => void;
}): JSX.Element {
  const current: Record<string, Record<string, unknown>> =
    value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, Record<string, unknown>>) : {};
  const activeTypes = Object.keys(current);
  const availableToAdd = catalog.filter((entry) => !activeTypes.includes(entry.type));

  function addEntry(type: string): void {
    onChange({ ...current, [type]: {} });
  }

  function removeEntry(type: string): void {
    const next = { ...current };
    delete next[type];
    onChange(next);
  }

  function updateEntry(type: string, params: Record<string, unknown>): void {
    onChange({ ...current, [type]: params });
  }

  return (
    <div className="callback-list-editor">
      {activeTypes.map((type) => (
        <CallbackItem
          key={type}
          label={catalog.find((candidate) => candidate.type === type)?.label ?? type}
          params={catalog.find((candidate) => candidate.type === type)?.params ?? []}
          values={current[type] ?? {}}
          onChange={(next) => updateEntry(type, next)}
          onRemove={() => removeEntry(type)}
        />
      ))}
      <AddCallback options={availableToAdd.map((entry) => ({ value: entry.type, label: entry.label }))} onAdd={addEntry} />
    </div>
  );
}

// The raw TrainerConfig's callbacks: a list of {ClassName: {kwargs}}, each
// class at most once (TrainerConfig rejects duplicates).
function CallbackSpecListEditor({
  catalog,
  value,
  onChange,
}: {
  catalog: CallbackCatalogEntry[];
  value: unknown;
  onChange: (value: Record<string, Record<string, unknown>>[]) => void;
}): JSX.Element {
  const current: [string, Record<string, unknown>][] = (Array.isArray(value) ? value : []).flatMap((item) => {
    const entry = item && typeof item === 'object' && !Array.isArray(item) ? Object.entries(item as Record<string, unknown>) : [];
    return entry.length === 1 ? [[entry[0][0], asRecord(entry[0][1])] as [string, Record<string, unknown>]] : [];
  });
  const write = (next: [string, Record<string, unknown>][]): void => onChange(next.map(([className, params]) => ({ [className]: params })));
  const available = catalog.filter((entry) => !current.some(([className]) => className === entry.class_name));

  return (
    <div className="callback-list-editor">
      {current.map(([className, params], index) => (
        <CallbackItem
          key={className}
          label={className}
          params={catalog.find((entry) => entry.class_name === className)?.params ?? []}
          values={params}
          onChange={(next) => write(current.map((item, i) => (i === index ? [className, next] : item)))}
          onRemove={() => write(current.filter((_, i) => i !== index))}
        />
      ))}
      <AddCallback options={available.map((entry) => ({ value: entry.class_name, label: entry.label }))} onAdd={(className) => write([...current, [className, {}]])} />
    </div>
  );
}

function CallbackItem({
  label,
  params,
  values,
  onChange,
  onRemove,
}: {
  label: string;
  params: CatalogParam[];
  values: Record<string, unknown>;
  onChange: (next: Record<string, unknown>) => void;
  onRemove: () => void;
}): JSX.Element {
  return (
    <div className="callback-list-editor__item">
      <div className="callback-list-editor__item-header">
        <span className="callback-list-editor__item-name">{label}</span>
        <button type="button" className="callback-list-editor__remove" onClick={onRemove} title="Remove callback">
          remove
        </button>
      </div>
      {params.length > 0 ? <ParamsEditor params={params} values={values} onChange={onChange} /> : <p className="fragment-builder__message">No parameters.</p>}
    </div>
  );
}

function AddCallback({ options, onAdd }: { options: { value: string; label: string }[]; onAdd: (value: string) => void }): JSX.Element | null {
  if (options.length === 0) return null;
  return (
    <Dropdown
      value=""
      options={[{ value: '', label: '+ Add callback...' }, ...options]}
      onChange={(next) => {
        if (next) onAdd(next);
      }}
    />
  );
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : {};
}

// optimizer_kwargs / scheduler_kwargs: the kwargs of the chosen optimizer or
// scheduler, as regular inputs.
function KwargsEditor({ params, value, onChange }: { params: CatalogParam[]; value: unknown; onChange: (value: Record<string, unknown>) => void }): JSX.Element {
  if (params.length === 0) return <p className="fragment-builder__message">No options for this choice.</p>;
  return (
    <div className="callback-list-editor__item">
      <ParamsEditor params={params} values={asRecord(value)} onChange={onChange} />
    </div>
  );
}

// param_group_overrides: each group chooses parameters by its selectors (match:
// a regex on their names, ndim: their number of dimensions, module: the class of
// their layer) and overrides some optimizer options for them, e.g. no weight
// decay on biases and normalisation parameters: {ndim: 1, weight_decay: 0}.
function ParamGroupsEditor({
  selectors,
  options,
  value,
  onChange,
}: {
  selectors: CatalogParam[];
  options: CatalogParam[];
  value: unknown;
  onChange: (value: Record<string, unknown>[]) => void;
}): JSX.Element {
  const groups: Record<string, unknown>[] = Array.isArray(value) ? value.map(asRecord) : [];
  const isSelector = (key: string): boolean => selectors.some((param) => param.name === key);
  const part = (group: Record<string, unknown>, selecting: boolean): Record<string, unknown> =>
    Object.fromEntries(Object.entries(group).filter(([key]) => isSelector(key) === selecting));

  function updateGroup(index: number, next: Record<string, unknown>): void {
    onChange(groups.map((group, i) => (i === index ? next : group)));
  }

  return (
    <div className="callback-list-editor">
      {groups.map((group, index) => {
        const chosenBy = part(group, true);
        const overrides = part(group, false);
        return (
          <div key={index} className="callback-list-editor__item">
            <div className="callback-list-editor__item-header">
              <span>Parameter group {index + 1}</span>
              <button type="button" className="callback-list-editor__remove" onClick={() => onChange(groups.filter((_, i) => i !== index))} title="Remove group">
                remove
              </button>
            </div>
            <ParamsEditor params={selectors} values={chosenBy} onChange={(next) => updateGroup(index, { ...next, ...overrides })} />
            <ParamsEditor params={options} values={overrides} onChange={(next) => updateGroup(index, { ...chosenBy, ...next })} />
          </div>
        );
      })}
      <button type="button" className="params-editor__add" onClick={() => onChange([...groups, { match: '' }])}>
        + Add parameter group
      </button>
    </div>
  );
}

// The engine's InitSpec: a torch.nn.init function by name, or {name: {options}}.
type InitSpec = string | Record<string, Record<string, unknown>>;

function parseInitSpec(value: unknown): { name: string; options: Record<string, unknown> } {
  if (typeof value === 'string') return { name: value, options: {} };
  const entries = Object.entries(asRecord(value));
  if (entries.length !== 1) return { name: '', options: {} };
  const [name, options] = entries[0];
  return { name, options: asRecord(options) };
}

// A weight initialisation ('init' of a layer, or of the whole network): a
// torch.nn.init function and its options. Written as just the name until
// an option is set, e.g. 'xavier_uniform' or {trunc_normal: {std: 0.01}}.
function InitControl({
  functions,
  value,
  contextVariables,
  onChange,
}: {
  functions: Record<string, CatalogParam[]>;
  value: unknown;
  contextVariables?: string[];
  onChange: (value: InitSpec | null) => void;
}): JSX.Element {
  const { name, options } = parseInitSpec(value);
  const params: CatalogParam[] = functions[name] ?? [];
  return (
    <div className="callback-list-editor">
      <Dropdown
        value={name}
        options={[{ value: '', label: '(PyTorch default)' }, ...Object.keys(functions).map((fn) => ({ value: fn, label: fn }))]}
        onChange={(next) => onChange(next === '' ? null : next)}
      />
      {name && params.length > 0 && (
        <div className="callback-list-editor__item">
          <ParamsEditor
            params={params}
            values={options}
            contextVariables={contextVariables}
            onChange={(next) => onChange(Object.keys(next).length > 0 ? { [name]: next } : name)}
          />
        </div>
      )}
    </div>
  );
}

// A penalty on a layer's weight added to the training loss, e.g. {l2: 0.01}:
// each strength is optional, and none set means no regularizer.
function RegularizerControl({
  params,
  value,
  contextVariables,
  onChange,
}: {
  params: CatalogParam[];
  value: unknown;
  contextVariables?: string[];
  onChange: (value: Record<string, unknown> | null) => void;
}): JSX.Element {
  return (
    <div className="callback-list-editor__item">
      <ParamsEditor
        params={params}
        values={asRecord(value)}
        contextVariables={contextVariables}
        onChange={(next) => onChange(Object.keys(next).length > 0 ? next : null)}
      />
      <p className="fragment-builder__message">
        Added to the training loss for this layer's weight (not its bias). The Trainer's weight_decay instead acts on every parameter at
        once: with Adam it equals an L2 of λ/2 on all of them, bias and BatchNorm included; AdamW decays them apart from the loss.
      </p>
    </div>
  );
}

type NumberMode = 'number' | 'variable' | 'expression';

const NUMBER_MODES: { mode: NumberMode; label: string; title: string }[] = [
  { mode: 'number', label: '123', title: 'A fixed number' },
  { mode: 'variable', label: '$', title: 'A context variable ($n_channels, $sfreq, ...)' },
  { mode: 'expression', label: '=', title: 'An expression over the context variables, e.g. floor($sfreq * 0.1)' },
];

// A numeric param of a block, which the engine also accepts as a context
// variable ('$sfreq') or an expression over them ('=floor($sfreq * 0.1)') -
// so a kernel defined in seconds works at any sampling rate.
function ContextNumberControl({
  base,
  value,
  contextVariables,
  onChange,
}: {
  base: 'int' | 'float';
  value: unknown;
  contextVariables: string[];
  onChange: (value: unknown) => void;
}): JSX.Element {
  const mode: NumberMode = isExpression(value) ? 'expression' : isContextRef(value) ? 'variable' : 'number';

  function switchTo(next: NumberMode): void {
    if (next === mode) return;
    if (next === 'number') onChange(0);
    else if (next === 'variable') onChange(`$${contextVariables[0]}`);
    // Carries the current number or variable over as the expression's start.
    else onChange(`=${value === null || value === undefined ? '' : String(value)}`);
  }

  return (
    <div className="param-row__numeric-with-var">
      {mode === 'variable' && (
        <Dropdown
          value={(value as string).slice(1)}
          options={contextVariables.map((name) => ({ value: name, label: `$${name}` }))}
          onChange={(next) => onChange(`$${next}`)}
        />
      )}
      {mode === 'expression' && (
        <span className="param-row__expression">
          <span className="param-row__expression-prefix">=</span>
          <input
            type="text"
            className="param-row__input"
            placeholder="floor($sfreq * 0.1)"
            spellCheck={false}
            value={(value as string).slice(1)}
            onChange={(event) => onChange(`=${event.target.value}`)}
          />
        </span>
      )}
      {mode === 'number' && (
        <input
          type="number"
          className="param-row__input"
          step={base === 'float' ? 'any' : 1}
          value={value === null || value === undefined ? '' : String(value)}
          onChange={(event) => onChange(coerceScalar(base, event.target.value))}
        />
      )}
      <span className="param-row__mode-toggle">
        {NUMBER_MODES.map((option) => (
          <button
            key={option.mode}
            type="button"
            className={option.mode === mode ? 'param-row__var-toggle param-row__var-toggle--active' : 'param-row__var-toggle'}
            title={option.title}
            onClick={() => switchTo(option.mode)}
          >
            {option.label}
          </button>
        ))}
      </span>
    </div>
  );
}
