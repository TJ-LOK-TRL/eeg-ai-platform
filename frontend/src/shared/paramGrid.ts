// Several values of one parameter to search over: a list, or a Python-style
// range {range: [start, stop, step?]} - the editor's shorthand for a long
// run of values, written out as the list in the engine's param_grid.
export interface GridRange {
  range: number[];
}

export type GridValues = unknown[] | GridRange;

export function isGridRange(value: unknown): value is GridRange {
  return (
    value !== null &&
    typeof value === 'object' &&
    !Array.isArray(value) &&
    Object.keys(value).length === 1 &&
    Array.isArray((value as GridRange).range)
  );
}

export function isGridValues(value: unknown): value is GridValues {
  return Array.isArray(value) || isGridRange(value);
}

const RANGE_TEXT = /^range\(\s*(-?\d+)\s*,\s*(-?\d+)\s*(?:,\s*(-?\d+)\s*)?\)$/;

// 'range(0, 2000)' / 'range(5, 100, 5)' -> {range: [...]}; null for anything else.
export function parseGridRange(text: string): GridRange | null {
  const match = RANGE_TEXT.exec(text.trim());
  if (!match) return null;
  return { range: match.slice(1).filter((part) => part !== undefined).map(Number) };
}

export function formatGridRange(grid: GridRange): string {
  return `range(${grid.range.join(', ')})`;
}

// The first value a grid tries - what a param falls back to without it.
export function firstGridValue(grid: GridValues): unknown {
  return Array.isArray(grid) ? grid[0] : grid.range[0];
}
