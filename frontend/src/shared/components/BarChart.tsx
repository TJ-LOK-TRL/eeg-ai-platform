import { useMemo, useState } from 'react';

export interface BarChartSeries {
  key: string;
  name: string;
  color: string;
}

export interface BarChartGroup {
  label: string;
  values: Record<string, number>; // seriesKey -> value
}

interface BarChartProps {
  groups: BarChartGroup[];
  series: BarChartSeries[];
  height?: number;
  yFormat?: (value: number) => string;
  // Symmetric zero-centered y-axis, bars growing up or down from the
  // baseline - for polarity data (e.g. ERD/ERS, a % change that can go
  // either way). Series keep their per-entity color either way (see
  // chartColors.ts) - direction encodes the sign, color still encodes
  // identity, consistent with every other chart in this dashboard.
  diverging?: boolean;
}

const WIDTH = 480;
const PAD_LEFT = 40;
const PAD_RIGHT = 12;
const PAD_TOP = 12;
const PAD_BOTTOM = 28;
const GRID_STEPS = 4;
const MAX_BAR_WIDTH = 24;
const BAR_GAP = 2;
const BAR_RADIUS = 4;

// A rect from the zero baseline (yBase) out to the bar's tip (yTip) - the
// end away from the baseline gets the 4px round, the end at the baseline
// stays square, whichever direction the bar points (see the dataviz
// skill's marks-and-anatomy.md: "4px rounded data-end, square at the
// baseline").
function roundedBarPath(x: number, width: number, yTip: number, yBase: number, radius: number): string {
  const height = Math.abs(yBase - yTip);
  const r = Math.min(radius, width / 2, height);
  if (r <= 0 || height <= 0) return `M${x},${yBase} L${x},${yTip} L${x + width},${yTip} L${x + width},${yBase} Z`;
  if (yTip < yBase) {
    // Positive bar: tip is above the baseline - round the top.
    return [
      `M${x},${yBase}`,
      `L${x},${yTip + r}`,
      `Q${x},${yTip} ${x + r},${yTip}`,
      `L${x + width - r},${yTip}`,
      `Q${x + width},${yTip} ${x + width},${yTip + r}`,
      `L${x + width},${yBase}`,
      'Z',
    ].join(' ');
  }
  // Negative bar: tip is below the baseline - round the bottom instead.
  return [
    `M${x},${yBase}`,
    `L${x},${yTip - r}`,
    `Q${x},${yTip} ${x + r},${yTip}`,
    `L${x + width - r},${yTip}`,
    `Q${x + width},${yTip} ${x + width},${yTip - r}`,
    `L${x + width},${yBase}`,
    'Z',
  ].join(' ');
}

export function BarChart({ groups, series, height = 200, yFormat = (v) => v.toFixed(2), diverging = false }: BarChartProps): JSX.Element {
  const [hovered, setHovered] = useState<{ group: number; series: string } | null>(null);

  const { yMin, yMax } = useMemo(() => {
    const all = groups.flatMap((g) => series.map((s) => g.values[s.key] ?? 0));
    if (diverging) {
      const maxAbs = Math.max(1e-9, ...all.map((v) => Math.abs(v))) * 1.15;
      return { yMin: -maxAbs, yMax: maxAbs };
    }
    const rawMax = Math.max(0, ...all);
    return { yMin: 0, yMax: rawMax === 0 ? 1 : rawMax * 1.15 };
  }, [groups, series, diverging]);

  const plotWidth = WIDTH - PAD_LEFT - PAD_RIGHT;
  const plotHeight = height - PAD_TOP - PAD_BOTTOM;

  function scaleY(v: number): number {
    return PAD_TOP + plotHeight - ((v - yMin) / (yMax - yMin)) * plotHeight;
  }
  const yBase = scaleY(0);

  const groupWidth = groups.length > 0 ? plotWidth / groups.length : plotWidth;
  const rawBarWidth = (groupWidth - BAR_GAP * (series.length - 1)) / Math.max(series.length, 1);
  const barWidth = Math.max(1, Math.min(MAX_BAR_WIDTH, rawBarWidth));
  const barsTotalWidth = barWidth * series.length + BAR_GAP * (series.length - 1);

  const gridYs = diverging
    ? [yMin, yMin / 2, 0, yMax / 2, yMax]
    : Array.from({ length: GRID_STEPS + 1 }, (_, i) => (yMax * i) / GRID_STEPS);

  return (
    <div className="bar-chart">
      {series.length > 1 && (
        <div className="bar-chart__legend">
          {series.map((s) => (
            <span key={s.key} className="bar-chart__legend-item">
              <span className="bar-chart__legend-swatch" style={{ backgroundColor: s.color }} />
              {s.name}
            </span>
          ))}
        </div>
      )}
      <svg viewBox={`0 0 ${WIDTH} ${height}`} className="bar-chart__svg" style={{ height }}>
        {gridYs.map((gy) => (
          <line
            key={gy}
            x1={PAD_LEFT}
            x2={WIDTH - PAD_RIGHT}
            y1={scaleY(gy)}
            y2={scaleY(gy)}
            className={gy === 0 && diverging ? 'bar-chart__gridline bar-chart__gridline--baseline' : 'bar-chart__gridline'}
          />
        ))}
        {gridYs.map((gy) => (
          <text key={`label-${gy}`} x={PAD_LEFT - 6} y={scaleY(gy)} className="bar-chart__axis-label" textAnchor="end" dominantBaseline="middle">
            {yFormat(gy)}
          </text>
        ))}

        {groups.map((group, gi) => {
          const groupStart = PAD_LEFT + gi * groupWidth + (groupWidth - barsTotalWidth) / 2;
          return (
            <g key={group.label}>
              {series.map((s, si) => {
                const value = group.values[s.key] ?? 0;
                const x = groupStart + si * (barWidth + BAR_GAP);
                const yTip = scaleY(value);
                const isHovered = hovered?.group === gi && hovered.series === s.key;
                return (
                  <path
                    key={s.key}
                    d={roundedBarPath(x, barWidth, yTip, yBase, BAR_RADIUS)}
                    fill={s.color}
                    opacity={isHovered ? 1 : 0.85}
                    className="bar-chart__bar"
                    onPointerEnter={() => setHovered({ group: gi, series: s.key })}
                    onPointerLeave={() => setHovered((h) => (h?.group === gi && h.series === s.key ? null : h))}
                  >
                    <title>{`${group.label} · ${s.name}: ${yFormat(value)}`}</title>
                  </path>
                );
              })}
              <text x={PAD_LEFT + gi * groupWidth + groupWidth / 2} y={height - PAD_BOTTOM + 14} className="bar-chart__axis-label" textAnchor="middle">
                {group.label}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
