import { useMemo } from 'react';

import { DIVERGING_MID, DIVERGING_NEGATIVE, DIVERGING_POSITIVE, mixHex } from '../chartColors';

interface HeatmapProps {
  labels: string[];
  matrix: number[][];
  size?: number;
  // Symmetric domain around 0 - correlation-style data where -domain and
  // +domain are the two poles and 0 is "no relationship".
  domain?: number;
}

function colorFor(value: number, domain: number): string {
  const t = Math.max(-1, Math.min(1, value / domain));
  return t < 0 ? mixHex(DIVERGING_MID, DIVERGING_NEGATIVE, -t) : mixHex(DIVERGING_MID, DIVERGING_POSITIVE, t);
}

// Channel-by-channel correlation as a diverging heatmap - see
// src/analysis/connectivity.py's channel_correlation. Dense channel counts
// (some datasets carry 60+) fall back to tick-free axes with per-cell hover
// (native <title>) rather than crowding illegible tick labels.
export function Heatmap({ labels, matrix, size = 320, domain = 1 }: HeatmapProps): JSX.Element {
  const n = labels.length;
  const showTicks = n <= 24;
  const padLeft = showTicks ? 64 : 8;
  const padTop = showTicks ? 64 : 8;
  const padRight = 8;
  const plotSize = size - padLeft - padRight;
  const cell = n > 0 ? plotSize / n : plotSize;

  const legendStops = useMemo(() => [-1, -0.5, 0, 0.5, 1].map((t) => ({ t, color: colorFor(t * domain, domain) })), [domain]);

  return (
    <div className="heatmap">
      <svg viewBox={`0 0 ${size} ${size}`} className="heatmap__svg" style={{ width: size, height: size }}>
        {matrix.map((row, i) =>
          row.map((value, j) => (
            <rect
              key={`${i}-${j}`}
              x={padLeft + j * cell}
              y={padTop + i * cell}
              width={Math.max(cell - 0.5, 0.5)}
              height={Math.max(cell - 0.5, 0.5)}
              fill={colorFor(value, domain)}
              className="heatmap__cell"
            >
              <title>{`${labels[i]} ↔ ${labels[j]}: ${value.toFixed(2)}`}</title>
            </rect>
          )),
        )}
        {showTicks &&
          labels.map((label, i) => (
            <text key={`row-${label}`} x={padLeft - 6} y={padTop + i * cell + cell / 2} className="heatmap__axis-label" textAnchor="end" dominantBaseline="middle">
              {label}
            </text>
          ))}
        {showTicks &&
          labels.map((label, j) => (
            <text
              key={`col-${label}`}
              x={padLeft + j * cell + cell / 2}
              y={padTop - 6}
              className="heatmap__axis-label"
              textAnchor="start"
              dominantBaseline="middle"
              transform={`rotate(-60, ${padLeft + j * cell + cell / 2}, ${padTop - 6})`}
            >
              {label}
            </text>
          ))}
      </svg>
      <div className="heatmap__legend">
        <span className="heatmap__legend-label">{(-domain).toFixed(1)}</span>
        <span className="heatmap__legend-bar">
          {legendStops.map((stop) => (
            <span key={stop.t} className="heatmap__legend-stop" style={{ backgroundColor: stop.color }} />
          ))}
        </span>
        <span className="heatmap__legend-label">{domain.toFixed(1)}</span>
      </div>
    </div>
  );
}
