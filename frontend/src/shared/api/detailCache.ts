// Saved records that a compile reads by reference (a group's model, an
// experiment's model or preprocessing pipeline) are needed on every compile,
// which runs on every structural edit - one request per record and compile
// would flood the backend. Each id is fetched once and kept until it changes
// here (save or delete through this module) or may have changed elsewhere
// (the window regains focus: another tab could have saved it).

export interface DetailCache<T> {
  get: (id: number) => Promise<T>;
  forget: (id: number) => void;
}

const caches: Map<number, Promise<unknown>>[] = [];

export function createDetailCache<T>(fetchDetail: (id: number) => Promise<T>): DetailCache<T> {
  const entries = new Map<number, Promise<T>>();
  caches.push(entries as Map<number, Promise<unknown>>);
  return {
    get(id: number): Promise<T> {
      let entry = entries.get(id);
      if (!entry) {
        entry = fetchDetail(id);
        // A failed fetch isn't kept - the next compile tries again.
        entry.catch(() => entries.delete(id));
        entries.set(id, entry);
      }
      return entry;
    },
    forget(id: number): void {
      entries.delete(id);
    },
  };
}

if (typeof window !== 'undefined') {
  window.addEventListener('focus', () => caches.forEach((entries) => entries.clear()));
}
