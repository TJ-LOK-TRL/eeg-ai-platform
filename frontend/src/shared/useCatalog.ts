import { useEffect, useState } from 'react';

import { apiErrorMessage } from './api/client';
import { fetchCatalog, type CatalogName, type Catalogs } from './api/catalogs';

export interface CatalogState<T> {
  data: T | null;
  loading: boolean;
  error: string;
}

// One engine catalog, loaded once on mount.
export function useCatalog<TName extends CatalogName>(name: TName): CatalogState<Catalogs[TName]> {
  const [state, setState] = useState<CatalogState<Catalogs[TName]>>({ data: null, loading: true, error: '' });

  useEffect(() => {
    let cancelled = false;
    fetchCatalog(name)
      .then((result) => {
        if (cancelled) return;
        if (result.status === 'SUCCESS' && result.result) setState({ data: result.result, loading: false, error: '' });
        else setState({ data: null, loading: false, error: result.error ?? `Failed to load the ${name} catalog` });
      })
      .catch((err: unknown) => {
        if (!cancelled) setState({ data: null, loading: false, error: apiErrorMessage(err, `Failed to load the ${name} catalog`) });
      });
    return () => {
      cancelled = true;
    };
  }, [name]);

  return state;
}
