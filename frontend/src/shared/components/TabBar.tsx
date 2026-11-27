import { useState } from 'react';

import { SelectionContextMenu } from './SelectionContextMenu';

const TAB_DRAG_MIME = 'application/eeg-site-tab';

export interface TabLike {
  id: string;
  name: string;
}

interface TabBarProps<T extends TabLike> {
  tabs: T[];
  activeTabId: string;
  onSelect: (id: string) => void;
  onClose: (id: string) => void;
  onDelete: (id: string) => void;
  onRename: (id: string, name: string) => void;
  onReorder: (draggedId: string, targetId: string) => void;
  // Receives the click event so a caller that needs to open a picker menu
  // (e.g. "which kind of tab?") can position it at the click point - a
  // plain single-kind tab system can just ignore the argument.
  onNew: (event: React.MouseEvent) => void;
  // Shows a trailing marker (e.g. "*" for unsaved) next to a tab's name.
  // Omit for tab systems with no such concept.
  isUnsaved?: (tab: T) => boolean;
  // Small marker (color dot, icon, ...) rendered before a tab's name - e.g.
  // to distinguish tab kinds at a glance in a canvas that mixes them. Omit
  // for tab systems with only one kind of tab.
  tabIcon?: (tab: T) => JSX.Element | null;
  // Rendered pinned to the right edge of the bar, after the tabs and "+"
  // button - for actions that relate to the whole tab bar, not one tab.
  rightSlot?: JSX.Element | null;
}

export function TabBar<T extends TabLike>({
  tabs,
  activeTabId,
  onSelect,
  onClose,
  onDelete,
  onRename,
  onReorder,
  onNew,
  isUnsaved,
  tabIcon,
  rightSlot,
}: TabBarProps<T>): JSX.Element {
  const [draggingId, setDraggingId] = useState<string | null>(null);
  const [tabMenu, setTabMenu] = useState<{ x: number; y: number; tabId: string } | null>(null);

  return (
    <div className="tab-bar">
      {tabs.map((tab) => (
        <TabItem
          key={tab.id}
          tab={tab}
          active={tab.id === activeTabId}
          dragging={tab.id === draggingId}
          closable={tabs.length > 1}
          unsaved={isUnsaved?.(tab) ?? false}
          icon={tabIcon?.(tab) ?? null}
          onSelect={() => onSelect(tab.id)}
          onClose={() => onClose(tab.id)}
          onRename={(name) => onRename(tab.id, name)}
          onDragStart={() => setDraggingId(tab.id)}
          onDragEnd={() => setDraggingId(null)}
          onDropTab={(draggedId) => onReorder(draggedId, tab.id)}
          onContextMenu={(x, y) => setTabMenu({ x, y, tabId: tab.id })}
        />
      ))}
      <button type="button" className="tab-bar__new" onClick={onNew} title="New tab">
        +
      </button>

      {rightSlot && <div className="tab-bar__right">{rightSlot}</div>}

      {tabMenu && (
        <SelectionContextMenu
          x={tabMenu.x}
          y={tabMenu.y}
          items={[{ label: 'Delete', onClick: () => onDelete(tabMenu.tabId) }]}
          onClose={() => setTabMenu(null)}
        />
      )}
    </div>
  );
}

interface TabItemProps<T extends TabLike> {
  tab: T;
  active: boolean;
  dragging: boolean;
  closable: boolean;
  unsaved: boolean;
  icon: JSX.Element | null;
  onSelect: () => void;
  onClose: () => void;
  onRename: (name: string) => void;
  onDragStart: () => void;
  onDragEnd: () => void;
  onDropTab: (draggedId: string) => void;
  onContextMenu: (x: number, y: number) => void;
}

function TabItem<T extends TabLike>({
  tab,
  active,
  dragging,
  closable,
  unsaved,
  icon,
  onSelect,
  onClose,
  onRename,
  onDragStart,
  onDragEnd,
  onDropTab,
  onContextMenu,
}: TabItemProps<T>): JSX.Element {
  const [editing, setEditing] = useState<boolean>(false);
  const [draft, setDraft] = useState<string>(tab.name);

  function commitRename(): void {
    setEditing(false);
    const trimmed = draft.trim();
    if (trimmed && trimmed !== tab.name) {
      onRename(trimmed);
    } else {
      setDraft(tab.name);
    }
  }

  const classNames = ['tab-item'];
  if (active) classNames.push('tab-item--active');
  if (dragging) classNames.push('tab-item--dragging');

  return (
    <div
      className={classNames.join(' ')}
      onClick={onSelect}
      onContextMenu={(event) => {
        event.preventDefault();
        onContextMenu(event.clientX, event.clientY);
      }}
      draggable
      onDragStart={(event) => {
        event.dataTransfer.setData(TAB_DRAG_MIME, tab.id);
        event.dataTransfer.effectAllowed = 'move';
        onDragStart();
      }}
      onDragEnd={onDragEnd}
      onDragOver={(event) => {
        event.preventDefault();
        event.dataTransfer.dropEffect = 'move';
      }}
      onDrop={(event) => {
        event.preventDefault();
        const draggedId = event.dataTransfer.getData(TAB_DRAG_MIME);
        if (draggedId && draggedId !== tab.id) onDropTab(draggedId);
      }}
    >
      {editing ? (
        <input
          className="tab-item__input"
          value={draft}
          autoFocus
          onClick={(event) => event.stopPropagation()}
          onChange={(event) => setDraft(event.target.value)}
          onBlur={commitRename}
          onKeyDown={(event) => {
            if (event.key === 'Enter') commitRename();
            if (event.key === 'Escape') {
              setDraft(tab.name);
              setEditing(false);
            }
          }}
        />
      ) : (
        <span className="tab-item__label" onDoubleClick={() => setEditing(true)}>
          {icon}
          {tab.name}
          {unsaved && <span className="tab-item__dirty">*</span>}
        </span>
      )}
      {closable && (
        <button
          type="button"
          className="tab-item__close"
          onClick={(event) => {
            event.stopPropagation();
            onClose();
          }}
          title="Close tab"
        >
          x
        </button>
      )}
    </div>
  );
}
