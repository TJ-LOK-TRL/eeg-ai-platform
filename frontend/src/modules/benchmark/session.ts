import { readUserStorage, writeUserStorage } from '../../shared/userStorage';
import { makeBlankBenchmark, type BenchmarkState } from './types';

const STORAGE_KEY = 'eeg-site:benchmark-session-v2';

interface StoredSession {
  benchmark: BenchmarkState;
  collapsedCardIds: string[];
  showYaml: boolean;
}

// Mirrors the Builder's own whole-session localStorage autosave (see
// modules/builder/session.ts) - an F5 shouldn't lose an in-progress draft
// (nor which entry cards were collapsed to tame a long dataset/model list,
// nor whether the YAML mirror was open) any more than it does there. This
// is separate from the DB-backed Save/Open flow, which is for named,
// intentionally-kept configs.
export function saveBenchmarkSession(userId: number, benchmark: BenchmarkState, collapsedCardIds: Set<string>, showYaml: boolean): void {
  try {
    const stored: StoredSession = { benchmark, collapsedCardIds: [...collapsedCardIds], showYaml };
    writeUserStorage(STORAGE_KEY, userId, JSON.stringify(stored));
  } catch {
    // Quota exceeded, private browsing, etc. - losing the draft on reload in
    // that case is no worse than before this existed.
  }
}

export function loadBenchmarkSession(userId: number): { benchmark: BenchmarkState; collapsedCardIds: Set<string>; showYaml: boolean } | null {
  try {
    const raw = readUserStorage(STORAGE_KEY, userId);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<StoredSession> | null;
    if (!parsed || typeof parsed !== 'object' || !parsed.benchmark) return null;
    return {
      // A session saved before a BenchmarkState field existed (e.g.
      // `parallel`) simply won't have that key in its parsed JSON - merging
      // over makeBlankBenchmark()'s defaults backfills exactly those,
      // same as tabFromStored does for the Builder's own session.
      benchmark: { ...makeBlankBenchmark(), ...parsed.benchmark },
      collapsedCardIds: new Set(Array.isArray(parsed.collapsedCardIds) ? parsed.collapsedCardIds : []),
      showYaml: Boolean(parsed.showYaml),
    };
  } catch {
    return null;
  }
}
