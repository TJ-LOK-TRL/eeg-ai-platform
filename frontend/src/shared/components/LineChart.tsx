import { useMemo, useState } from 'react';

export interface LineChartPoint {
  x: number;
  y: number;
}

export interface LineChartSeries {
  name: string;
  color: string;
  points: LineChartPoint[];
}

interface LineChartProps {
  series: LineChartSeries[];
  height?: number;
  yFormat?: (value: number) => string;
  xLabel?: string;
}

const WIDTH = 480;
const PAD_LEFT = 44;
const PAD_RIGHT = 16;
const PAD_TOP = 12;
const PAD_BOTTOM = 24;
const GRID_STEPS = 4;

export function LineChart({ series, height = 160, yFormat = (v) => v.toFixed(2), xLabel = 'x' }: LineChartProps): JSX.Element {
  const [hoverX, setHoverX] = useState<number | null>(null);

  const nonEmpty = series.filter((s) => s.points.length > 0);
  const allPoints = nonEmpty.flatMap((s) => s.points);

  const { xMin, xMax, yMin, yMax } = useMemo(() => {
    if (allPoints.length === 0) return { xMin: 0, xMax: 1, yMin: 0, yMax: 1 };
    const xs = allPoints.map((p) => p.x);
    const ys = allPoints.map((p) => p.y);
    const rawYMin = Math.min(...ys);
    const rawYMax = Math.max(...ys);
    const pad = (rawYMax - rawYMin) * 0.1 || Math.abs(rawYMax) * 0.1 || 1;
    return {
      xMin: Math.min(...xs),
      xMax: Math.max(...xs, Math.min(...xs) + 1),
      yMin: rawYMin - pad,
      yMax: rawYMax + pad,
    };
  }, [allPoints]);

  const plotWidth = WIDTH - PAD_LEFT - PAD_RIGHT;
  const plotHeight = height - PAD_TOP - PAD_BOTTOM;

  function scaleX(x: number): number {
    if (xMax === xMin) return PAD_LEFT;
    return PAD_LEFT + ((x - xMin) / (xMax - xMin)) * plotWidth;
  }

  function scaleY(y: number): number {
    if (yMax === yMin) return PAD_TOP + plotHeight / 2;
    return PAD_TOP + plotHeight - ((y - yMin) / (yMax - yMin)) * plotHeight;
  }

  const gridYs = Array.from({ length: GRID_STEPS + 1 }, (_, i) => yMin + ((yMax - yMin) * i) / GRID_STEPS);

  const hoveredEpoch =
    hoverX === null || allPoints.length === 0
      ? null
      : allPoints.reduce((closest, p) => (Math.abs(p.x - hoverX) < Math.abs(closest - hoverX) ? p.x : closest), allPoints[0].x);

  return (
    <div className="line-chart">
      <div className="line-chart__legend">
        {series.map((s) => (
          <span key={s.name} className="line-chart__legend-item">
            <span className="line-chart__legend-swatch" style={{ backgroundColor: s.color }} />
            {s.name}
          </span>
        ))}
      </div>
      {nonEmpty.length === 0 ? (
        <div className="line-chart__placeholder" style={{ height }}>
          waiting for the first epoch...
        </div>
      ) : (
      <svg
        viewBox={`0 0 ${WIDTH} ${height}`}
        className="line-chart__svg"
        style={{ height }}
        onMouseMove={(event) => {
          const rect = event.currentTarget.getBoundingClientRect();
          const relX = ((event.clientX - rect.left) / rect.width) * WIDTH;
          const dataX = xMin + ((relX - PAD_LEFT) / plotWidth) * (xMax - xMin);
          setHoverX(dataX);
        }}
        onMouseLeave={() => setHoverX(null)}
      >
        {gridYs.map((gy) => (
          <line
            key={gy}
            x1={PAD_LEFT}
            x2={WIDTH - PAD_RIGHT}
            y1={scaleY(gy)}
            y2={scaleY(gy)}
            className="line-chart__gridline"
          />
        ))}
        {gridYs.map((gy) => (
          <text key={`label-${gy}`} x={PAD_LEFT - 6} y={scaleY(gy)} className="line-chart__axis-label" textAnchor="end" dominantBaseline="middle">
            {yFormat(gy)}
          </text>
        ))}

        {hoveredEpoch !== null && (
          <line
            x1={scaleX(hoveredEpoch)}
            x2={scaleX(hoveredEpoch)}
            y1={PAD_TOP}
            y2={PAD_TOP + plotHeight}
            className="line-chart__crosshair"
          />
        )}

        {nonEmpty.map((s) => {
          const path = s.points.map((p, i) => `${i === 0 ? 'M' : 'L'}${scaleX(p.x)},${scaleY(p.y)}`).join(' ');
          const last = s.points[s.points.length - 1];
          return (
            <g key={s.name}>
              <path d={path} stroke={s.color} className="line-chart__line" fill="none" />
              <circle cx={scaleX(last.x)} cy={scaleY(last.y)} r={4} fill={s.color} className="line-chart__end-dot" />
            </g>
          );
        })}

        {hoveredEpoch !== null && (
          <g transform={`translate(${Math.min(scaleX(hoveredEpoch) + 8, WIDTH - PAD_RIGHT - 90)}, ${PAD_TOP})`}>
            <rect width={90} height={16 * nonEmpty.length + 20} className="line-chart__tooltip-bg" rx={4} />
            <text x={8} y={14} className="line-chart__tooltip-title">
              {xLabel} {Math.round(hoveredEpoch)}
            </text>
            {nonEmpty.map((s, i) => {
              const nearest = s.points.reduce((a, b) => (Math.abs(b.x - hoveredEpoch) < Math.abs(a.x - hoveredEpoch) ? b : a));
              return (
                <text key={s.name} x={8} y={30 + i * 16} className="line-chart__tooltip-row">
                  <tspan fill={s.color}>{'● '}</tspan>
                  {yFormat(nearest.y)}
                </text>
              );
            })}
          </g>
        )}
      </svg>
      )}
    </div>
  );
}
