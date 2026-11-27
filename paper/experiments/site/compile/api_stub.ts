// Saved records come from JSON files instead of the backend.
type Rec = { id: number; name: string; nodes: Record<string, unknown>[]; edges: Record<string, unknown>[] };
const g = globalThis as unknown as { RECORDS: { frag: Rec[]; pre: Rec[] } };
export type ModelSummary = { id: number; name: string; is_complete: boolean; updated_at: string };
export async function getReferencedModel(id: number): Promise<Rec> {
  const rec = g.RECORDS.frag.find((r) => r.id === id);
  if (!rec) throw new Error(`no fragment ${id}`);
  return rec;
}
export async function getReferencedPreprocessingModel(id: number): Promise<Rec> {
  const rec = g.RECORDS.pre.find((r) => r.id === id);
  if (!rec) throw new Error(`no preprocessing ${id}`);
  return rec;
}
