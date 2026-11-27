import type { CatalogParam } from '../../shared/api/fragment';
import { isGridRange, isGridValues, type GridValues } from '../../shared/paramGrid';
import { parseTypeHint } from '../../shared/paramTypeHint';

// A classical model's hyperparameter search (PipelineClassifier's
// param_grid): some params of the steps and the classifier take several
// values, and the best combination is picked by an inner search (its cv) on
// each outer fold's training data only - the test fold is never used for it.

// The parts whose params can be searched.
export const SEARCHABLE_KINDS = ['step', 'classifier'] as const;
export type SearchableKind = (typeof SEARCHABLE_KINDS)[number];

export function isSearchableKind(kind: string): kind is SearchableKind {
  return (SEARCHABLE_KINDS as readonly string[]).includes(kind);
}

// A node's edited values, split back into its fixed params and its grid.
// A list-typed param's list (e.g. MLP's hidden_layer_sizes) is its value,
// not a grid.
export function splitGridValues(
  values: Record<string, unknown>,
  catalogParams: CatalogParam[],
): { params: Record<string, unknown>; grid: Record<string, GridValues> } {
  const listTyped = new Set(catalogParams.filter((param) => parseTypeHint(param.type_hint).isList).map((param) => param.name));
  const params: Record<string, unknown> = {};
  const grid: Record<string, GridValues> = {};
  for (const [name, value] of Object.entries(values)) {
    if (isGridValues(value) && !listTyped.has(name)) grid[name] = value;
    else params[name] = value;
  }
  return { params, grid };
}

// The values a grid tries, as param_grid lists them: a range is the site's
// shorthand, written out in full.
export function gridList(values: GridValues): unknown[] {
  if (!isGridRange(values)) return values;
  const [start, stop, step = 1] = values.range.length === 1 ? [0, values.range[0]] : values.range;
  const list: number[] = [];
  for (let value = start; step > 0 ? value < stop : value > stop; value += step) list.push(value);
  return list;
}

// Shorter than this, a list reads fine as it is.
const MIN_RANGE_LENGTH = 10;

// param_grid's list back to what the editor shows: a long run of evenly
// spaced integers (e.g. 2000 seeds) as a range, anything else as the list.
export function compactGrid(values: unknown[]): GridValues {
  if (values.length < MIN_RANGE_LENGTH || !values.every((value) => Number.isInteger(value))) return values;
  const numbers = values as number[];
  const step = numbers[1] - numbers[0];
  if (step === 0 || numbers.some((value, index) => value !== numbers[0] + index * step)) return values;
  const stop = numbers[numbers.length - 1] + step;
  return { range: step === 1 ? [numbers[0], stop] : [numbers[0], stop, step] };
}
