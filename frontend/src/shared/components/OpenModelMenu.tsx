import { useEffect, useRef, useState } from 'react';

export interface OpenableModelSummary {
  id: number;
  name: string;
}

interface OpenModelMenuProps<T extends OpenableModelSummary> {
  fetchModels: () => Promise<T[]>;
  onOpen: (id: number) => void;
}

export function OpenModelMenu<T extends OpenableModelSummary>({ fetchModels, onOpen }: OpenModelMenuProps<T>): JSX.Element {
  const [isOpen, setIsOpen] = useState<boolean>(false);
  const [models, setModels] = useState<T[]>([]);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string>('');
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!isOpen) return;
    function handleClickOutside(event: MouseEvent): void {
      if (containerRef.current && !containerRef.current.contains(event.target as Node)) setIsOpen(false);
    }
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, [isOpen]);

  async function handleToggle(): Promise<void> {
    if (isOpen) {
      setIsOpen(false);
      return;
    }
    setIsOpen(true);
    setLoading(true);
    try {
      setModels(await fetchModels());
      setError('');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load models');
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="open-model-menu" ref={containerRef}>
      <button type="button" onClick={() => void handleToggle()}>
        Open
      </button>
      {isOpen && (
        <div className="open-model-menu__dropdown">
          {loading && <p>Loading...</p>}
          {error && <p className="fragment-builder__message--error">{error}</p>}
          {!loading && !error && models.length === 0 && <p>No saved models yet.</p>}
          {models.map((model) => (
            <button
              key={model.id}
              type="button"
              className="open-model-menu__item"
              onClick={() => {
                onOpen(model.id);
                setIsOpen(false);
              }}
            >
              {model.name}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
