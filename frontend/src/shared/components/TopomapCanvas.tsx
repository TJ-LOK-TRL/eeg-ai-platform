import { forwardRef, useEffect, useMemo, useRef, useState } from 'react';

import { hexToRgb } from '../chartColors';

export interface TopomapCanvasProps {
  channelNames: string[];
  positions: [number, number][]; // MNE's own normalised head coordinates (see src/analysis/topomap.py) - origin at Cz, y+ = anterior
  frames: number[][]; // (n_frames, n_channels)
  // Midpoint (seconds) of each frame's window - precomputed once by the
  // caller (shared across every tile in a row) rather than recomputed here
  // on every animation tick.
  frameMidpoints: number[];
  currentTime: number; // seconds - any value, not just a discrete frame; interpolated between the two bracketing frames
  // Shared across every tile a caller renders together, so switching tiles
  // or scrubbing time never renormalizes the color scale - the same color
  // always means the same magnitude.
  domain: [number, number];
  lowColor: string;
  highColor: string;
  size?: number;
  label?: string;
  labelColor?: string;
}

const GRID = 56;
const IDW_POWER = 2;
// Margin (as a fraction of `size`) left blank around the drawn head circle
// on every side - the nose triangle pokes out into this margin (the
// traditional topomap look), and it keeps the interpolated field's edge
// from ever touching this component's own bounding box.
const PADDING_FRACTION = 0.1;

function interpolateValues(frames: number[][], midpoints: number[], t: number): number[] {
  const n = frames.length;
  if (n === 0) return [];
  if (n === 1 || t <= midpoints[0]) return frames[0];
  if (t >= midpoints[n - 1]) return frames[n - 1];
  for (let i = 0; i < n - 1; i++) {
    if (t >= midpoints[i] && t <= midpoints[i + 1]) {
      const span = midpoints[i + 1] - midpoints[i] || 1;
      const frac = (t - midpoints[i]) / span;
      return frames[i].map((v, c) => v + (frames[i + 1][c] - v) * frac);
    }
  }
  return frames[n - 1];
}

// Animated scalp topography for one series (a class, or the all-trials
// combined series) - purely controlled, no play/pause/scrubbing state of
// its own (see TopomapBlock, which owns one shared clock for a whole row of
// these so they animate in lockstep and stay comparable). A canvas paints
// the continuous interpolated field; a same-sized SVG layer on top places
// the actual electrodes (hoverable, named) and the head outline, so the
// smooth field never has to sacrifice per-mark interactivity.
export const TopomapCanvas = forwardRef<HTMLCanvasElement, TopomapCanvasProps>(function TopomapCanvas(
  { channelNames, positions, frames, frameMidpoints, currentTime, domain, lowColor, highColor, size = 150, label, labelColor },
  forwardedRef,
) {
  const localRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const [hovered, setHovered] = useState<number | null>(null);

  // Sized to this dataset's own electrode layout (MNE's docstring only
  // gives "~0.095" as an approximate figure) plus a small margin, so no
  // electrode ever renders outside the drawn scalp circle.
  const headRadius = useMemo(
    () => Math.max(1e-6, ...positions.map(([x, y]) => Math.sqrt(x * x + y * y))) * 1.15,
    [positions],
  );

  const padding = size * PADDING_FRACTION;
  const drawSize = size - 2 * padding;
  const drawRadius = drawSize / 2;
  const scale = drawRadius / headRadius;
  const toPixel = (x: number, y: number): [number, number] => [size / 2 + x * scale, size / 2 - y * scale];

  // Inverse-distance-weighted interpolation weights, precomputed once per
  // layout/grid (not per repaint) - a lightweight stand-in for MNE's own
  // cubic topomap interpolation. Normalised (each cell's weights already
  // sum to 1) so painting a frame is just a dot product, no per-pixel
  // sqrt/pow, which is what keeps a whole row of these repaintable at a
  // smooth frame rate.
  const { weights, inside } = useMemo(() => {
    const n = positions.length;
    const w = new Float32Array(GRID * GRID * n);
    const ins = new Uint8Array(GRID * GRID);
    for (let gy = 0; gy < GRID; gy++) {
      const ny = -(((gy + 0.5) / GRID - 0.5) * 2 * headRadius);
      for (let gx = 0; gx < GRID; gx++) {
        const nx = ((gx + 0.5) / GRID - 0.5) * 2 * headRadius;
        const cell = gy * GRID + gx;
        if (nx * nx + ny * ny > headRadius * headRadius) continue;
        ins[cell] = 1;
        const base = cell * n;
        let sum = 0;
        for (let c = 0; c < n; c++) {
          const dx = nx - positions[c][0];
          const dy = ny - positions[c][1];
          const wgt = 1 / (dx * dx + dy * dy + 1e-5) ** (IDW_POWER / 2);
          w[base + c] = wgt;
          sum += wgt;
        }
        if (sum > 0) for (let c = 0; c < n; c++) w[base + c] /= sum;
      }
    }
    return { weights: w, inside: ins };
  }, [positions, headRadius]);

  const currentValues = useMemo(() => interpolateValues(frames, frameMidpoints, currentTime), [frames, frameMidpoints, currentTime]);

  useEffect(() => {
    const canvas = localRef.current;
    if (!canvas) return;
    if (!offscreenRef.current) offscreenRef.current = document.createElement('canvas');
    const off = offscreenRef.current;
    off.width = GRID;
    off.height = GRID;
    const offCtx = off.getContext('2d');
    const ctx = canvas.getContext('2d');
    if (!offCtx || !ctx) return;

    const [domainMin, domainMax] = domain;
    const span = domainMax - domainMin || 1;
    const [lowR, lowG, lowB] = hexToRgb(lowColor);
    const [highR, highG, highB] = hexToRgb(highColor);
    const n = positions.length;
    const image = offCtx.createImageData(GRID, GRID);

    for (let cell = 0; cell < GRID * GRID; cell++) {
      const idx = cell * 4;
      if (!inside[cell]) {
        image.data[idx + 3] = 0;
        continue;
      }
      let v = 0;
      const base = cell * n;
      for (let c = 0; c < n; c++) v += weights[base + c] * (currentValues[c] ?? 0);
      const t = Math.max(0, Math.min(1, (v - domainMin) / span));
      image.data[idx] = lowR + (highR - lowR) * t;
      image.data[idx + 1] = lowG + (highG - lowG) * t;
      image.data[idx + 2] = lowB + (highB - lowB) * t;
      image.data[idx + 3] = 255;
    }
    offCtx.putImageData(image, 0, 0);

    ctx.clearRect(0, 0, size, size);
    ctx.imageSmoothingEnabled = true;
    // Drawn inset by `padding` on every side (not edge-to-edge) so the
    // head circle leaves room for the nose to poke out above its rim - see
    // the SVG overlay below, which uses the exact same padding/scale.
    ctx.drawImage(off, 0, 0, GRID, GRID, padding, padding, drawSize, drawSize);
  }, [currentValues, domain, weights, inside, positions.length, size, lowColor, highColor, padding, drawSize]);

  const rimY = size / 2 - drawRadius; // top of the drawn head circle
  const noseTipY = Math.max(1, rimY - padding * 0.75);
  const noseBaseY = rimY + 2;
  const noseHalfWidth = Math.max(4, drawRadius * 0.12);

  const hoveredPos = hovered !== null ? toPixel(positions[hovered][0], positions[hovered][1]) : null;
  const tooltipBelow = hoveredPos !== null && hoveredPos[1] < size * 0.3;

  return (
    <div className="topomap-canvas">
      {label && (
        <span className="topomap-canvas__label" style={labelColor ? { color: labelColor } : undefined}>
          {label}
        </span>
      )}
      <div className="topomap-canvas__wrap" style={{ width: size, height: size }}>
        <canvas
          ref={(node) => {
            localRef.current = node;
            if (typeof forwardedRef === 'function') forwardedRef(node);
            else if (forwardedRef) forwardedRef.current = node;
          }}
          width={size}
          height={size}
          className="topomap-canvas__canvas"
        />
        <svg viewBox={`0 0 ${size} ${size}`} className="topomap-canvas__overlay">
          <circle cx={size / 2} cy={size / 2} r={drawRadius - 1} className="topomap-canvas__head-outline" />
          <path
            d={`M${size / 2 - noseHalfWidth},${noseBaseY} L${size / 2},${noseTipY} L${size / 2 + noseHalfWidth},${noseBaseY}`}
            className="topomap-canvas__nose"
          />
          {channelNames.map((name, i) => {
            const [px, py] = toPixel(positions[i][0], positions[i][1]);
            return (
              <circle
                key={name}
                cx={px}
                cy={py}
                r={Math.max(1.5, size * 0.017)}
                className="topomap-canvas__electrode"
                onPointerEnter={() => setHovered(i)}
                onPointerLeave={() => setHovered((h) => (h === i ? null : h))}
              />
            );
          })}
          {hovered !== null && hoveredPos && (
            <g transform={`translate(${hoveredPos[0]}, ${tooltipBelow ? hoveredPos[1] + 6 : hoveredPos[1] - 6})`}>
              {(() => {
                const text = `${channelNames[hovered]}: ${(currentValues[hovered] ?? 0).toFixed(2)}`;
                const boxWidth = Math.max(36, text.length * 4.6);
                const boxHeight = 14;
                const x = Math.min(Math.max(-boxWidth / 2, -hoveredPos[0]), size - hoveredPos[0] - boxWidth);
                const y = tooltipBelow ? 2 : -boxHeight - 2;
                return (
                  <g transform={`translate(${x}, ${y})`}>
                    <rect width={boxWidth} height={boxHeight} rx={3} className="topomap-canvas__tooltip-bg" />
                    <text x={boxWidth / 2} y={boxHeight / 2 + 3} textAnchor="middle" className="topomap-canvas__tooltip-text">
                      {text}
                    </text>
                  </g>
                );
              })()}
            </g>
          )}
        </svg>
      </div>
    </div>
  );
});
