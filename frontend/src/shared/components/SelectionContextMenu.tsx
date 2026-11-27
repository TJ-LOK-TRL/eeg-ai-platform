export interface ContextMenuItem {
  label: string;
  onClick: () => void;
  disabled?: boolean;
}

interface SelectionContextMenuProps {
  x: number;
  y: number;
  items: ContextMenuItem[];
  onClose: () => void;
}

export function SelectionContextMenu({ x, y, items, onClose }: SelectionContextMenuProps): JSX.Element {
  return (
    <>
      <div className="selection-menu__overlay" onClick={onClose} onContextMenu={(event) => event.preventDefault()} />
      <div className="selection-menu" style={{ left: x, top: y }}>
        {items.map((item) => (
          <button
            key={item.label}
            type="button"
            className="selection-menu__item"
            disabled={item.disabled}
            onClick={() => {
              item.onClick();
              onClose();
            }}
          >
            {item.label}
          </button>
        ))}
      </div>
    </>
  );
}
