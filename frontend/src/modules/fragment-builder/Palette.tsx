import { useMemo, useState } from 'react';

import type { BlockCatalog, CatalogBlockEntry, ModelSummary } from '../../shared/api/fragment';
import { PaletteItem, PaletteNote, PaletteSection, PaletteShell } from '../../shared/components/Palette';

export const PALETTE_DRAG_MIME = 'application/fragment-block';

export type PaletteDragPayload =
  | ({ kind: 'catalog' } & CatalogBlockEntry)
  | { kind: 'group'; savedModelId: number; name: string };

// Merge and End are not real engine classes - they are UI-only markers.
// Merge tells the compiler which fuse mode to use where parallel branches
// reconverge. End marks a graph as a complete, standalone architecture
// (as opposed to an open-ended fragment safe to reuse as a Group). Both are
// dragged from the palette exactly like any catalog entry.
const MERGE_ENTRY: CatalogBlockEntry = { type: 'Merge', label: 'Merge', fixed: {}, params: [] };
const END_ENTRY: CatalogBlockEntry = { type: 'End', label: 'End', fixed: {}, params: [] };

interface PaletteProps {
  catalog: BlockCatalog | null;
  loading: boolean;
  error: string;
  savedModels: ModelSummary[];
}

export function Palette({ catalog, loading, error, savedModels }: PaletteProps): JSX.Element {
  const [query, setQuery] = useState<string>('');
  const searching = query.trim() !== '';

  const structural = useMemo(() => filterEntries([MERGE_ENTRY, END_ENTRY], query), [query]);
  const fragmentBlocks = useMemo(
    () => filterEntries(catalog?.fragment_blocks ?? [], query),
    [catalog, query],
  );
  const torchLayers = useMemo(
    () => filterEntries(catalog?.torch_layers ?? [], query),
    [catalog, query],
  );
  const customModels = useMemo(() => {
    const normalized = query.trim().toLowerCase();
    const reusable = savedModels.filter((model) => !model.is_complete);
    return normalized ? reusable.filter((model) => model.name.toLowerCase().includes(normalized)) : reusable;
  }, [savedModels, query]);

  return (
    <PaletteShell title="Blocks" query={query} onQueryChange={setQuery} searchPlaceholder="Search blocks...">
      {loading && <PaletteNote>Loading catalog...</PaletteNote>}
      {error && <PaletteNote tone="error">{error}</PaletteNote>}
      {!loading && !error && (
        <>
          <PaletteSection id="fragment.structural" title="Structural" count={structural.length} forceOpen={searching}>
            {structural.map((entry) => (
              <CatalogPaletteItem key={entry.type} entry={entry} />
            ))}
          </PaletteSection>
          {customModels.length > 0 && (
            <PaletteSection id="fragment.custom" title="Custom" count={customModels.length} forceOpen={searching}>
              {customModels.map((model) => (
                <PaletteItem
                  key={model.id}
                  mime={PALETTE_DRAG_MIME}
                  payload={{ kind: 'group', savedModelId: model.id, name: model.name } satisfies PaletteDragPayload}
                  variant="reference"
                  title={`Insert a live reference to "${model.name}"`}
                >
                  {model.name}
                </PaletteItem>
              ))}
            </PaletteSection>
          )}
          <PaletteSection id="fragment.blocks" title="Fragment blocks" count={fragmentBlocks.length} forceOpen={searching}>
            {fragmentBlocks.map((entry) => (
              <CatalogPaletteItem key={`${entry.type}-${entry.label}`} entry={entry} />
            ))}
          </PaletteSection>
          <PaletteSection id="fragment.layers" title="Torch layers" count={torchLayers.length} forceOpen={searching}>
            {torchLayers.map((entry) => (
              <CatalogPaletteItem key={`${entry.type}-${entry.label}`} entry={entry} />
            ))}
          </PaletteSection>
        </>
      )}
    </PaletteShell>
  );
}

function filterEntries(entries: CatalogBlockEntry[], query: string): CatalogBlockEntry[] {
  const normalized = query.trim().toLowerCase();
  if (!normalized) return entries;
  return entries.filter((entry) => entry.label.toLowerCase().includes(normalized));
}

function CatalogPaletteItem({ entry }: { entry: CatalogBlockEntry }): JSX.Element {
  return (
    <PaletteItem
      mime={PALETTE_DRAG_MIME}
      payload={{ kind: 'catalog', ...entry } satisfies PaletteDragPayload}
      title={entry.params.map((param) => param.name).join(', ')}
    >
      {entry.label}
    </PaletteItem>
  );
}
