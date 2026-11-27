// Bundles compile.ts with the site's own frontend code (frontend/src), so the
// experiment graphs are compiled to engine specs exactly as the browser does.
//     node paper/experiments/site/compile/build.mjs   (writes compile.cjs and canvas_from_yaml.cjs next to it)
import * as esbuild from '../../../../frontend/node_modules/esbuild/lib/main.js';
import path from 'path';
import { fileURLToPath } from 'url';

const here = path.dirname(fileURLToPath(import.meta.url));
const frontend = path.resolve(here, '../../../../frontend');
for (const entry of ['compile', 'canvas_from_yaml']) await esbuild.build({
  entryPoints: [path.join(here, `${entry}.ts`)], bundle: true, platform: 'node', outfile: path.join(here, `${entry}.cjs`), logLevel: 'warning',
  nodePaths: [path.join(frontend, 'node_modules')],
  plugins: [{ name: 'site', setup(b) {
    b.onResolve({ filter: /^SRC\// }, (a) => ({ path: path.join(frontend, 'src', a.path.slice(4)) + '.ts' }));
    // Saved fragments and pipelines come from JSON files instead of the backend.
    b.onResolve({ filter: /shared\/api\/(fragment|preprocessing)$/ }, () => ({ path: path.join(here, 'api_stub.ts') }));
  } }],
});
