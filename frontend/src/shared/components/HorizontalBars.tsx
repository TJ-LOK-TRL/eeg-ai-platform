export interface HorizontalBarItem {
  label: string;
  value: number;
  color: string;
}

interface HorizontalBarsProps {
  items: HorizontalBarItem[];
  format?: (value: number) => string;
  maxHeight?: number;
}

// Track-and-fill bars, plain HTML/CSS - used for anything that's "one
// magnitude per named category": class counts, per-class entropy, or a
// per-channel spatial power ranking. A category's color is either a fixed
// per-entity hue (classes - see chartColors.ts) or a single flat sequential
// hue when the rows are a ranking rather than an identity set (channels).
export function HorizontalBars({ items, format = (v) => v.toFixed(2), maxHeight }: HorizontalBarsProps): JSX.Element {
  const maxValue = Math.max(1e-9, ...items.map((item) => item.value));

  return (
    <div className="horizontal-bars" style={maxHeight ? { maxHeight, overflowY: 'auto' } : undefined}>
      {items.map((item) => (
        <div key={item.label} className="horizontal-bars__row">
          <span className="horizontal-bars__label" title={item.label}>
            <span className="horizontal-bars__swatch" style={{ backgroundColor: item.color }} />
            {item.label}
          </span>
          <span className="horizontal-bars__track">
            <span className="horizontal-bars__fill" style={{ width: `${(item.value / maxValue) * 100}%`, backgroundColor: item.color }} />
          </span>
          <span className="horizontal-bars__value">{format(item.value)}</span>
        </div>
      ))}
    </div>
  );
}
