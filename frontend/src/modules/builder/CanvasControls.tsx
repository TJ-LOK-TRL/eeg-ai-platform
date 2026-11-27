import type { AutoLayoutOrientation } from '../../shared/autoLayout';

interface CanvasControlsProps {
  // Only shown when the active (fragment) tab has at least one fold.
  showFoldToggle: boolean;
  allFoldsCollapsed: boolean;
  onToggleAllFolds: () => void;
  onAutoLayout: (orientation: AutoLayoutOrientation) => void;
}

// The buttons overlaid on the canvas itself: collapse/expand every fold, and
// the two Auto-organize directions.
export function CanvasControls({ showFoldToggle, allFoldsCollapsed, onToggleAllFolds, onAutoLayout }: CanvasControlsProps): JSX.Element {
  return (
    <>
      {showFoldToggle && (
        <button
          type="button"
          className={
            allFoldsCollapsed ? 'fragment-builder__fold-toggle-all fragment-builder__fold-toggle-all--collapsed' : 'fragment-builder__fold-toggle-all'
          }
          onClick={onToggleAllFolds}
          title={allFoldsCollapsed ? 'Expand all folds' : 'Collapse all folds'}
        >
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round">
            <polyline points="6 9 12 15 18 9" />
          </svg>
        </button>
      )}
      <div className="fragment-builder__auto-layout">
        <button type="button" className="fragment-builder__auto-layout-btn" onClick={() => onAutoLayout('vertical')} title="Auto-organize (vertical)">
          <AutoLayoutIcon />
        </button>
        <button
          type="button"
          className="fragment-builder__auto-layout-btn fragment-builder__auto-layout-btn--horizontal"
          onClick={() => onAutoLayout('horizontal')}
          title="Auto-organize (horizontal)"
        >
          <AutoLayoutIcon />
        </button>
      </div>
    </>
  );
}

// Same glyph for both directions - the --horizontal modifier rotates it in CSS.
function AutoLayoutIcon(): JSX.Element {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round">
      <circle cx="12" cy="4" r="2" />
      <circle cx="7" cy="12" r="2" />
      <circle cx="17" cy="12" r="2" />
      <circle cx="12" cy="20" r="2" />
      <path d="M12 6v3M9.3 13.2 11 18M14.7 13.2 13 18" />
    </svg>
  );
}
