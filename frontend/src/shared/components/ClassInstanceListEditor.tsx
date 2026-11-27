import { ParamsEditor, type NestedCatalogEntry } from './ParamsEditor';
import { Dropdown } from './Dropdown';

// Shared components don't reach into a domain module (fragment-builder/ids)
// just for this - a short random suffix is all a React list key and a
// removal target need.
function makeInstanceId(): string {
  return `step-${Math.random().toString(36).slice(2, 10)}`;
}

export interface ClassInstanceEntry {
  id: string;
  className: string;
  params: Record<string, unknown>;
}

interface ClassInstanceListEditorProps {
  catalog: NestedCatalogEntry[];
  value: ClassInstanceEntry[];
  onChange: (next: ClassInstanceEntry[]) => void;
  addLabel?: string;
  emptyMessage?: string;
}

// A repeatable list of "class + its own params" entries - like
// CallbackListEditor, but a list rather than a dict, so the same class can
// appear more than once (e.g. two ClipNormalizer steps with different
// bounds), which the Trainer's callbacks deliberately forbid but a
// preprocessing/split pipeline does not.
export function ClassInstanceListEditor({
  catalog,
  value,
  onChange,
  addLabel = '+ Add...',
  emptyMessage,
}: ClassInstanceListEditorProps): JSX.Element {
  function addEntry(type: string): void {
    onChange([...value, { id: makeInstanceId(), className: type, params: {} }]);
  }

  function removeEntry(id: string): void {
    onChange(value.filter((entry) => entry.id !== id));
  }

  function updateEntry(id: string, params: Record<string, unknown>): void {
    onChange(value.map((entry) => (entry.id === id ? { ...entry, params } : entry)));
  }

  return (
    <div className="callback-list-editor">
      {value.length === 0 && emptyMessage && <p className="fragment-builder__message--muted">{emptyMessage}</p>}
      {value.map((entry) => {
        const catalogEntry = catalog.find((candidate) => candidate.type === entry.className);
        return (
          <div key={entry.id} className="callback-list-editor__item">
            <div className="callback-list-editor__item-header">
              <span className="callback-list-editor__item-name">{entry.className}</span>
              <button type="button" className="callback-list-editor__remove" onClick={() => removeEntry(entry.id)} title="Remove">
                remove
              </button>
            </div>
            {catalogEntry && catalogEntry.params.length > 0 ? (
              <ParamsEditor params={catalogEntry.params} values={entry.params} onChange={(next) => updateEntry(entry.id, next)} />
            ) : (
              <p className="fragment-builder__message--muted">No parameters.</p>
            )}
          </div>
        );
      })}

      {catalog.length > 0 && (
        <Dropdown
          value=""
          options={[{ value: '', label: addLabel }, ...catalog.map((entry) => ({ value: entry.type, label: entry.label }))]}
          onChange={(next) => {
            if (next) addEntry(next);
          }}
        />
      )}
    </div>
  );
}
