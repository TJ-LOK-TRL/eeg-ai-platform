// node compile.cjs <fragments.json> <experiments.json> <pipelines.json> <out.json>
// Compiles saved experiment graphs to the engine spec the site sends to its run queue.
import * as fs from 'fs';
import { compileExperimentGraph } from 'SRC/modules/experiment/yamlSync';
import { deserializeExperimentEdges, deserializeExperimentNodes } from 'SRC/modules/experiment/graph';

type Rec = { id: number; name: string; nodes: Record<string, unknown>[]; edges: Record<string, unknown>[] };
const [fragPath, expPath, prePath, outPath] = process.argv.slice(2);
const read = (p: string): Rec[] => JSON.parse(fs.readFileSync(p, 'utf8'));
(globalThis as unknown as { RECORDS: { frag: Rec[]; pre: Rec[] } }).RECORDS = { frag: read(fragPath), pre: read(prePath) };

async function main(): Promise<void> {
  const out: Record<string, { name: string; error: string | null; config: unknown }> = {};
  for (const rec of read(expPath)) {
    const result = await compileExperimentGraph(deserializeExperimentNodes(rec.nodes, () => undefined), deserializeExperimentEdges(rec.edges));
    out[String(rec.id)] = { name: rec.name, error: result.error ?? null, config: result.yamlConfig };
  }
  fs.writeFileSync(outPath, JSON.stringify(out, null, 1));
}
main().catch((err) => { console.error(err); process.exit(1); });
