// Fixed categorical order, validated (CVD-safe adjacent pairs, ≥3:1 against
// this app's #242424 dark surface) for this exact sequence - see the dataviz
// skill's palette.md. Never cycle or reorder per-chart: color must follow
// the entity (e.g. a class name) the same way across every chart it appears
// in, so index assignment has to be stable, not re-derived per chart.
export const CATEGORICAL_COLORS: readonly string[] = [
  '#3987e5', // blue
  '#008300', // green
  '#d55181', // magenta
  '#c98500', // yellow
  '#199e70', // aqua
  '#d95926', // orange
  '#9085e9', // violet
  '#e66767', // red
];

export function colorForIndex(index: number): string {
  return CATEGORICAL_COLORS[index % CATEGORICAL_COLORS.length];
}

// Stable label -> color assignment, in first-seen order - used so the same
// class keeps the same color across every chart in the analysis section
// (distribution, spectrum, band power) without each chart re-deriving it
// independently off its own local index.
export function assignCategoricalColors(labels: readonly string[]): Map<string, string> {
  return new Map(labels.map((label, index) => [label, colorForIndex(index)]));
}

// Diverging blue<->red pair for polarity data (e.g. correlation, -1..1)
// against this app's dark surface - see the dataviz skill's palette.md.
export const DIVERGING_NEGATIVE = '#3987e5';
export const DIVERGING_POSITIVE = '#e66767';
export const DIVERGING_MID = '#383835';

// Sequential single-hue ramp (magnitude, e.g. band power) - low recedes
// toward this app's dark surface, high is the same blue as categorical
// slot 1, per the dataviz skill's "sequential = one hue, light->dark".
export const SEQUENTIAL_LOW = '#242424';
export const SEQUENTIAL_HIGH = '#3987e5';

export function hexToRgb(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

// t in [0, 1] - t<0 or t>1 are clamped, not extrapolated (an out-of-domain
// value should read as "at the edge", never overshoot into an unrelated hue).
export function mixHex(a: string, b: string, t: number): string {
  const clamped = Math.max(0, Math.min(1, t));
  const [ar, ag, ab] = hexToRgb(a);
  const [br, bg, bb] = hexToRgb(b);
  const r = Math.round(lerp(ar, br, clamped));
  const g = Math.round(lerp(ag, bg, clamped));
  const bl = Math.round(lerp(ab, bb, clamped));
  return `rgb(${r}, ${g}, ${bl})`;
}
