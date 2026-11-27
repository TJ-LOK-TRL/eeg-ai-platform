import type { ReactNode } from 'react';

import { usePersistentToggle } from '../usePersistentToggle';

// The building blocks of every Builder editor's left-hand palette, so the
// three palettes (model, preprocessing, experiment) look and behave alike.

interface PaletteShellProps {
  title: string;
  query: string;
  onQueryChange: (query: string) => void;
  searchPlaceholder: string;
  children: ReactNode;
}

// Title and search stay put; the sections below scroll as one, each
// section's header sticking to the top while its items scroll past.
export function PaletteShell({ title, query, onQueryChange, searchPlaceholder, children }: PaletteShellProps): JSX.Element {
  return (
    <aside className="palette">
      <div className="palette__header">
        <h2>{title}</h2>
        <input
          className="palette__search"
          type="search"
          placeholder={searchPlaceholder}
          value={query}
          onChange={(event) => onQueryChange(event.target.value)}
        />
      </div>
      <div className="palette__body">{children}</div>
    </aside>
  );
}

interface PaletteSectionProps {
  // Open/closed is remembered per id in this browser, so it survives the
  // palette remounting on a tab switch and page reloads.
  id: string;
  title: string;
  count?: number;
  // While searching, every section shows its matches, collapsed or not.
  forceOpen?: boolean;
  action?: { label: string; title: string; onClick: () => void };
  children: ReactNode;
}

export function PaletteSection({ id, title, count, forceOpen = false, action, children }: PaletteSectionProps): JSX.Element {
  const [open, toggle] = usePersistentToggle(`palette-section:${id}`, true);
  const shown = open || forceOpen;
  return (
    <section className="palette-section">
      <div className="palette-section__header">
        <button type="button" className="palette-section__toggle" aria-expanded={shown} onClick={toggle}>
          <span className={shown ? 'palette-section__chevron palette-section__chevron--open' : 'palette-section__chevron'} aria-hidden="true">
            ›
          </span>
          {title}
          {count !== undefined && <span className="palette-section__count">{count}</span>}
        </button>
        {action && (
          <button type="button" className="palette-section__action" title={action.title} onClick={action.onClick}>
            {action.label}
          </button>
        )}
      </div>
      {shown && <div className="palette-section__items">{children}</div>}
    </section>
  );
}

export function PaletteNote({ tone = 'muted', children }: { tone?: 'muted' | 'error'; children: ReactNode }): JSX.Element {
  return <p className={`palette-note palette-note--${tone}`}>{children}</p>;
}

// 'reference': a live reference to something saved elsewhere (a reusable
// group, a complete model or pipeline), drawn dashed like its canvas node.
export type PaletteItemVariant = 'block' | 'reference' | 'dataset' | 'evaluator' | 'trainer' | 'encoder' | 'step' | 'classifier';

interface PaletteItemProps {
  // The drag MIME type the target canvas listens for, and what it receives.
  mime: string;
  payload: unknown;
  variant?: PaletteItemVariant;
  title?: string;
  children: ReactNode;
}

export function PaletteItem({ mime, payload, variant = 'block', title, children }: PaletteItemProps): JSX.Element {
  return (
    <div
      className={`palette-item palette-item--${variant}`}
      draggable
      title={title}
      onDragStart={(event) => {
        event.dataTransfer.setData(mime, JSON.stringify(payload));
        event.dataTransfer.effectAllowed = 'move';
      }}
    >
      {children}
    </div>
  );
}
