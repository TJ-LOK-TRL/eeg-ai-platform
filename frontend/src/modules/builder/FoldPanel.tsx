interface FoldPanelProps {
  name: string;
  collapsed: boolean;
  onRename: (name: string) => void;
  onToggleCollapsed: () => void;
  onUngroup: () => void;
  onClose: () => void;
}

const VIEWS: { collapsed: boolean; label: string; title: string }[] = [
  { collapsed: true, label: 'Collapsed', title: 'Show the fold as one box' },
  { collapsed: false, label: 'Expanded', title: 'Show every block of the fold' },
];

// Side panel opened by left-clicking a Fold - the same Rename/Expand/
// Collapse/Ungroup controls as its right-click menu, as a reliable fallback.
// How it is shown and whether it exists are kept apart: the view only
// changes the drawing, Ungroup removes the fold itself.
export function FoldPanel({ name, collapsed, onRename, onToggleCollapsed, onUngroup, onClose }: FoldPanelProps): JSX.Element {
  return (
    <div className="block-edit-panel">
      <div className="block-edit-panel__header">
        <strong>Fold</strong>
        <div className="block-edit-panel__header-actions">
          <button type="button" onClick={onClose}>
            close
          </button>
        </div>
      </div>
      <p className="fragment-builder__message--muted">A named group of blocks in this model, written in the YAML as a Chain under a '# group: name' comment.</p>

      <label>
        Name
        <input type="text" value={name} onChange={(event) => onRename(event.target.value)} />
      </label>

      <div className="fold-panel__field">
        <span>View</span>
        <div className="params-editor__mode-toggle" role="group" aria-label="View">
          {VIEWS.map((view) => (
            <button
              key={view.label}
              type="button"
              title={view.title}
              aria-pressed={collapsed === view.collapsed}
              className={collapsed === view.collapsed ? 'params-editor__mode-btn params-editor__mode-btn--active' : 'params-editor__mode-btn'}
              onClick={() => {
                if (collapsed !== view.collapsed) onToggleCollapsed();
              }}
            >
              {view.label}
            </button>
          ))}
        </div>
      </div>

      <div className="fold-panel__danger">
        <button type="button" className="fold-panel__ungroup" onClick={onUngroup}>
          Ungroup
        </button>
        <p className="fragment-builder__message--muted">Removes the fold. Its blocks stay where they are.</p>
      </div>
    </div>
  );
}
