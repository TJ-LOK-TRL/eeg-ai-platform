import { useEffect, useMemo, useState } from 'react';

import { fetchCatalog } from '../../shared/api/catalogs';
import { paradigmLabel, type DatasetCatalogEntry } from '../../shared/api/dataset';
import { DatasetFacts } from '../experiment/DatasetFacts';
import { DatasetAnalysisSection } from './DatasetAnalysisSection';

export function DatasetsPage(): JSX.Element {
  const [datasets, setDatasets] = useState<DatasetCatalogEntry[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string>('');
  const [selectedName, setSelectedName] = useState<string | null>(null);
  const [search, setSearch] = useState<string>('');

  useEffect(() => {
    let cancelled = false;
    async function loadDatasets(): Promise<void> {
      try {
        const result = await fetchCatalog('datasets');
        if (cancelled) return;
        if (result.status === 'SUCCESS' && result.result) {
          setDatasets(result.result);
          if (result.result.length > 0) setSelectedName(result.result[0].name);
        } else {
          setError(result.error ?? 'Failed to load dataset catalog');
        }
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to load dataset catalog');
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    void loadDatasets();
    return () => {
      cancelled = true;
    };
  }, []);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return datasets;
    return datasets.filter(
      (entry) =>
        entry.name.toLowerCase().includes(q) ||
        entry.name.toLowerCase().includes(q) ||
        (entry.paradigm ?? '').toLowerCase().includes(q),
    );
  }, [datasets, search]);

  const selected = datasets.find((entry) => entry.name === selectedName) ?? null;

  return (
    <div className="page datasets-page">
      <h1>Datasets</h1>

      {loading && <p className="fragment-builder__message">Loading dataset catalog...</p>}
      {error && <p className="fragment-builder__message--error">{error}</p>}

      {!loading && !error && (
        <div className="datasets-page__layout">
          <div className="datasets-page__list">
            <input
              type="text"
              placeholder="Search datasets..."
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              className="datasets-page__search"
            />
            {filtered.map((entry) => (
              <button
                key={entry.name}
                type="button"
                className={entry.name === selectedName ? 'dataset-list-item dataset-list-item--active' : 'dataset-list-item'}
                onClick={() => setSelectedName(entry.name)}
              >
                <span className="dataset-list-item__name">{entry.name}</span>
                <span className="dataset-list-item__meta">
                  <span className="dataset-list-item__badge">{paradigmLabel(entry.paradigm)}</span>
                  {entry.subjects && <span>{entry.subjects.length} subjects</span>}
                </span>
              </button>
            ))}
            {filtered.length === 0 && <p className="fragment-builder__message--muted">No datasets match "{search}".</p>}
          </div>

          <div className="datasets-page__detail">
            {selected ? (
              <>
                <div className="datasets-page__detail-header">
                  <h2>{selected.name}</h2>
                  <span className="dataset-list-item__badge">{paradigmLabel(selected.paradigm)}</span>
                </div>

                <DatasetFacts entry={selected} />

                <h2 className="datasets-page__section-title">Analysis</h2>
                <DatasetAnalysisSection key={selected.name} datasetName={selected.name} subjects={selected.subjects} />
              </>
            ) : (
              <p className="fragment-builder__message--muted">Select a dataset to see its details.</p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
