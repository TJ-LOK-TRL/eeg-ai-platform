interface ToggleChipProps {
  label: string;
  selected: boolean;
  onClick: () => void;
  // Accent used for the selected state's border/background/text - defaults
  // to the app's own accent indigo. Pass a series color (e.g. a class's own
  // categorical hue) to keep a toggle visually tied to that same color
  // everywhere else it appears.
  color?: string;
}

// A pill toggle - the one selection control this app uses everywhere
// instead of a native checkbox/radio/select, so a group of them (subjects,
// classes, ...) reads as a consistent, on-brand control rather than
// browser-default chrome.
export function ToggleChip({ label, selected, onClick, color = '#646cff' }: ToggleChipProps): JSX.Element {
  return (
    <button
      type="button"
      className={selected ? 'toggle-chip toggle-chip--selected' : 'toggle-chip'}
      style={selected ? { borderColor: color, backgroundColor: `${color}26`, color } : undefined}
      onClick={onClick}
      aria-pressed={selected}
    >
      {label}
    </button>
  );
}
