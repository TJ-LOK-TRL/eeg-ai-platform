import { useMemo, useState } from 'react';

import type { CatalogParam } from '../../shared/api/fragment';
import type { PreprocessingCatalog, PreprocessingCatalogEntry, PreprocessingModelSummary } from '../../shared/api/preprocessing';
import { PaletteItem, PaletteNote, PaletteSection, PaletteShell } from '../../shared/components/Palette';

export const PREPROCESSING_DRAG_MIME = 'application/preprocessing-block';

export type PreprocessingDragPayload =
  | { kind: 'step'; type: string; label: string; params: CatalogParam[] }
  | { kind: 'groupRef'; savedModelId: number; name: string };

interface PaletteProps {
  catalog: PreprocessingCatalog | null;
  loading: boolean;
  error: string;
  savedModels: PreprocessingModelSummary[];
}

export function Palette({ catalog, loading, error, savedModels }: PaletteProps): JSX.Element {
  const [query, setQuery] = useState<string>('');
  const normalized = query.trim().toLowerCase();

  // Where each kind of step can go: recording steps before the trials are cut
  // (Recordings), preprocessors in any stage, augmentations on each split.
  const sections = useMemo(() => {
    const filtered = (entries: PreprocessingCatalogEntry[] | undefined): PreprocessingCatalogEntry[] =>
      normalized ? (entries ?? []).filter((entry) => entry.label.toLowerCase().includes(normalized)) : entries ?? [];
    return [
      { id: 'preprocessing.recording', title: 'Recording steps (Recordings)', entries: filtered(catalog?.recording_steps) },
      { id: 'preprocessing.preprocessors', title: 'Preprocessors (any stage)', entries: filtered(catalog?.preprocessors) },
      { id: 'preprocessing.augmentations', title: 'Augmentations (Split)', entries: filtered(catalog?.augmentations) },
    ];
  }, [catalog, normalized]);

  const customGroups = useMemo(() => {
    const reusable = savedModels.filter((model) => !model.is_complete);
    return normalized ? reusable.filter((model) => model.name.toLowerCase().includes(normalized)) : reusable;
  }, [savedModels, normalized]);

  return (
    <PaletteShell title="Palette" query={query} onQueryChange={setQuery} searchPlaceholder="Search steps...">
      {loading && <PaletteNote>Loading catalog...</PaletteNote>}
      {error && <PaletteNote tone="error">{error}</PaletteNote>}
      {!loading && !error && (
        <>
          {customGroups.length > 0 && (
            <PaletteSection id="preprocessing.custom" title="Custom" count={customGroups.length} forceOpen={normalized !== ''}>
              {customGroups.map((model) => (
                <PaletteItem
                  key={model.id}
                  mime={PREPROCESSING_DRAG_MIME}
                  payload={{ kind: 'groupRef', savedModelId: model.id, name: model.name } satisfies PreprocessingDragPayload}
                  variant="reference"
                  title={`Insert a live reference to "${model.name}"`}
                >
                  {model.name}
                </PaletteItem>
              ))}
            </PaletteSection>
          )}
          {sections.map((section) => (
            <PaletteSection key={section.id} id={section.id} title={section.title} count={section.entries.length} forceOpen={normalized !== ''}>
              {section.entries.map((entry) => (
                <PaletteItem
                  key={entry.type}
                  mime={PREPROCESSING_DRAG_MIME}
                  payload={{ kind: 'step', type: entry.type, label: entry.label, params: entry.params } satisfies PreprocessingDragPayload}
                  title={entry.params.map((param) => param.name).join(', ')}
                >
                  {entry.label}
                </PaletteItem>
              ))}
            </PaletteSection>
          ))}
          <PaletteNote>The epoching step (how the trials are cut) is the experiment's: its Epoching node.</PaletteNote>
        </>
      )}
    </PaletteShell>
  );
}
