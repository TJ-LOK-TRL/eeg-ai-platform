// node canvas_from_yaml.cjs <model.yaml> <out.json>
// A {FragmentModel: ...} raw spec as the canvas graph the Model Editor would build from
// it when the YAML is pasted in its panel: {nodes, edges}, ready to save as a model.
import * as fs from 'fs';
import { compiledToGraph, serializeEdges, serializeNodes } from 'SRC/modules/fragment-builder/graph';
import { yamlTextToCompiledAsync } from 'SRC/modules/fragment-builder/yamlSync';

const [inPath, outPath] = process.argv.slice(2);

async function main(): Promise<void> {
  const { compiled, options } = await yamlTextToCompiledAsync(fs.readFileSync(inPath, 'utf8'), []);
  const { nodes, edges } = compiledToGraph(compiled, () => undefined, { options, complete: true });
  fs.writeFileSync(outPath, JSON.stringify({ nodes: serializeNodes(nodes), edges: serializeEdges(edges) }, null, 1));
}
main().catch((err) => { console.error(err); process.exit(1); });
