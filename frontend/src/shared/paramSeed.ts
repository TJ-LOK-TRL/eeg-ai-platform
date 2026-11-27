import type { CatalogParam } from './api/fragment';

export interface ParamSeedEntry {
  // Arguments that identify the entry (see CatalogBlockEntry.fixed).
  fixed?: Record<string, unknown>;
  params: CatalogParam[];
}

export function buildDefaultParams(entry: ParamSeedEntry): Record<string, unknown> {
  const params: Record<string, unknown> = { ...entry.fixed };
  for (const param of entry.params) {
    if (param.required) {
      params[param.name] = seedValue(param);
    }
  }
  return params;
}

function seedValue(param: CatalogParam): unknown {
  if (param.default !== null && param.default !== undefined) {
    return param.default;
  }
  const hint = param.type_hint.toLowerCase();
  if (hint.includes('bool')) return false;
  if (hint.includes('float')) return 0.1;
  if (hint.includes('int')) return 1;
  if (hint.includes('str')) return '';
  if (hint.includes('tuple') || hint.includes('list')) return [1];
  return 1;
}
