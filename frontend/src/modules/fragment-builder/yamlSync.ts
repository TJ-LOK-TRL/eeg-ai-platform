import { compileGraphAsync, deserializeEdges, deserializeNodes, modelOptionsOf } from './graph';
import { makeBlockId } from './ids';
import type { ModelOptions, CompiledBlock } from './types';
import { getReferencedModel, type ModelSummary } from '../../shared/api/fragment';
import {
  classSpec,
  parseSpecYaml,
  pathKey,
  placeAnnotations,
  requireClassSpec,
  shortClassName,
  specYamlText,
  type AnnotatedSpec,
  type Params,
  type SpecName,
  type SpecPath,
  type SpecSource,
} from '../../shared/specYaml';

// A model built in the Model Editor is the engine's raw FragmentModel spec -
// the same one an experiment's NNWrapper takes as its nn_model:
//
//   FragmentModel:
//     specs: $specs
//     hparams: {FragmentHParams: {}}
//     init: xavier_uniform                       # the model's options (Start)
//     blocks:
//       - LayerBlock: {layer_cls: <Conv1d>, out_channels: 8, kernel_size: 3}
//       # group: Encoder                         # a saved group, or a fold
//       - Chain:
//           blocks: [...]
//       - InitScope:                             # a saved group with its own init
//           init: kaiming_uniform
//           block: {Chain: {blocks: [...]}}
//       - Parallel:                              # a fork and its Merge
//           fuse: concat
//           blocks: [<one block per branch>, {Chain: {blocks: [...]}}]
//
// The engine knows nothing of saved groups or folds: both are Chains, named
// by a '# group: <name>' comment (see shared/specYaml.ts). An unnamed Chain is
// just its blocks in a row.

export const FRAGMENT_MODEL = 'FragmentModel';
const CHAIN = 'Chain';
const INIT_SCOPE = 'InitScope';
const PARALLEL = 'Parallel';
// Parallel's own default, for a spec that leaves fuse out.
const DEFAULT_FUSE = 'average';

// FragmentModel's arguments the canvas doesn't edit: the data specs, filled
// in by the engine, and its hparams, which have no fields.
const FRAGMENT_MODEL_FIXED: Params = { specs: '$specs', hparams: { FragmentHParams: {} } };

// A parsed model: its blocks, and the model's options next to them.
export interface ParsedArch {
  compiled: CompiledBlock[];
  options: ModelOptions;
}

// ── Compiled graph -> spec ───────────────────────────────────────────────────

export function fragmentModelSpec(compiled: CompiledBlock[], options: ModelOptions = {}): AnnotatedSpec<Params> {
  const blocks = blockListSpec(compiled);
  return placeAnnotations(blocks, [FRAGMENT_MODEL, 'blocks'], classSpec(FRAGMENT_MODEL, { ...FRAGMENT_MODEL_FIXED, ...options, blocks: blocks.spec }));
}

export function fragmentYamlText(compiled: CompiledBlock[], options: ModelOptions = {}): string {
  const { spec, names } = fragmentModelSpec(compiled, options);
  return specYamlText(spec, names);
}

// A parallel branch of one item is written as that item; a longer one (or an
// empty one, which passes its input through) as an unnamed Chain.
export function isSingleItemBranch(branch: CompiledBlock[]): boolean {
  return branch.length === 1;
}

function blockListSpec(items: CompiledBlock[]): AnnotatedSpec<unknown[]> {
  const result: AnnotatedSpec<unknown[]> = { spec: [], names: [], sources: [] };
  items.forEach((cb, index) => {
    const own = blockSpec(cb);
    const item = placeAnnotations(own, [index], own.spec);
    result.spec.push(item.spec);
    result.names.push(...item.names);
    result.sources.push(...item.sources);
  });
  return result;
}

function blockSpec(cb: CompiledBlock): AnnotatedSpec {
  if (cb.kind === 'block') {
    return { spec: classSpec(cb.type, cb.params), names: [], sources: [{ path: [], nodeId: cb.id, paramsPath: [cb.type] }] };
  }
  if (cb.kind === 'parallel') {
    const branches = cb.branches.map(branchSpec);
    const blocks = branches.map((branch) => branch.spec);
    const spec = classSpec(PARALLEL, { fuse: cb.fuse, blocks });
    const inner = branches.map((branch, index) => placeAnnotations(branch, [PARALLEL, 'blocks', index], branch.spec));
    return {
      spec,
      names: inner.flatMap((branch) => branch.names),
      // The Parallel as a whole is its Merge node, which holds fuse.
      sources: [{ path: [], nodeId: cb.mergeId, paramsPath: [PARALLEL] }, ...inner.flatMap((branch) => branch.sources)],
    };
  }
  // A saved group or a fold: a named Chain. A group's own options (its init)
  // cover only its blocks, through an InitScope around that Chain. A fold's
  // blocks are nodes of this canvas; a group's are another model's, edited in
  // its own tab - here, the group node stands for all of them.
  const chain = chainSpec(cb.children);
  const options: ModelOptions = cb.kind === 'group' ? (cb.options ?? {}) : {};
  const name: SpecName = { path: [], name: cb.name };
  const scoped = Object.keys(options).length === 0
    ? chain
    : placeAnnotations(chain, [INIT_SCOPE, 'block'], classSpec(INIT_SCOPE, { ...options, block: chain.spec }));
  const sources: SpecSource[] = cb.kind === 'group' ? [{ path: [], nodeId: cb.id }] : scoped.sources;
  return { spec: scoped.spec, names: [name, ...scoped.names], sources };
}

function chainSpec(items: CompiledBlock[]): AnnotatedSpec {
  const blocks = blockListSpec(items);
  return placeAnnotations(blocks, [CHAIN, 'blocks'], classSpec(CHAIN, { blocks: blocks.spec }));
}

function branchSpec(branch: CompiledBlock[]): AnnotatedSpec {
  return isSingleItemBranch(branch) ? blockSpec(branch[0]) : chainSpec(branch);
}

// ── Spec -> compiled graph ───────────────────────────────────────────────────
// Async because a named Chain may need to be checked against the saved
// models list (and, on a name match, fetched and compiled) to decide whether
// it's really a reference to that saved Group or just a fold that happens to
// share its name - see adoptOrFold.

export async function yamlTextToCompiledAsync(text: string, savedModels: ModelSummary[]): Promise<ParsedArch> {
  const { value, names } = parseSpecYaml(text);
  return parseFragmentModel(value, { names, savedModels }, []);
}

export interface SpecParseContext {
  // '# group: <name>' comments, by the path of the Chain they name.
  names: Map<string, string>;
  savedModels: ModelSummary[];
}

// value: the {FragmentModel: {...}} spec, written at `at` in the parsed text.
export async function parseFragmentModel(value: unknown, context: SpecParseContext, at: SpecPath): Promise<ParsedArch> {
  const [className, args] = requireClassSpec(value, 'The model');
  if (shortClassName(className) !== FRAGMENT_MODEL) {
    throw new Error(`The canvas builds a ${FRAGMENT_MODEL} from blocks, got ${className}.`);
  }
  const { specs: _specs, hparams: _hparams, blocks, ...options } = args;
  if (!Array.isArray(blocks)) throw new Error(`${FRAGMENT_MODEL} needs a "blocks" list.`);
  return { compiled: await parseBlockList(blocks, [...at, className, 'blocks'], context), options };
}

async function parseBlockList(items: unknown[], path: SpecPath, context: SpecParseContext): Promise<CompiledBlock[]> {
  const result: CompiledBlock[] = [];
  for (const [index, item] of items.entries()) {
    result.push(...(await parseItem(item, [...path, index], context)));
  }
  return result;
}

// One block spec -> the compiled blocks it stands for: one, or the blocks of
// an unnamed Chain spliced in place.
async function parseItem(item: unknown, path: SpecPath, context: SpecParseContext): Promise<CompiledBlock[]> {
  const [className, args] = requireClassSpec(item, `Block ${pathKey(path)}`);
  const name = context.names.get(pathKey(path));

  switch (shortClassName(className)) {
    case CHAIN: {
      const children = await parseChildren(args, [...path, className], context);
      return name === undefined ? children : [await adoptOrFold(name, children, context.savedModels, {})];
    }
    case INIT_SCOPE: {
      const { block, ...options } = args;
      if (name === undefined) {
        throw new Error(
          `${INIT_SCOPE} at ${pathKey(path)} needs a '# group: <name>' comment naming a saved group with these blocks: ` +
            "the canvas sets a group's own init in that group's Model options.",
        );
      }
      const [innerClass, innerArgs] = requireClassSpec(block, `${INIT_SCOPE}'s block`);
      const blockPath: SpecPath = [...path, className, 'block'];
      const children =
        shortClassName(innerClass) === CHAIN
          ? await parseChildren(innerArgs, [...blockPath, innerClass], context)
          : await parseItem(block, blockPath, context);
      return [await adoptOrFold(name, children, context.savedModels, options)];
    }
    case PARALLEL: {
      const { fuse, blocks } = args;
      if (!Array.isArray(blocks)) throw new Error(`${PARALLEL} at ${pathKey(path)} needs a "blocks" list, one per branch.`);
      const branches: CompiledBlock[][] = [];
      for (const [index, branch] of blocks.entries()) {
        branches.push(await parseBranch(branch, [...path, className, 'blocks', index], context));
      }
      return [{ kind: 'parallel', fuse: typeof fuse === 'string' ? fuse : DEFAULT_FUSE, branches, mergeId: makeBlockId() }];
    }
    default:
      // A YAML alias resolves every occurrence to the *same* object in
      // memory, not independent copies - each block still gets its own fresh
      // id, but without this clone their params would stay shared, so
      // editing one occurrence on the canvas would change every other one.
      return [{ kind: 'block', id: makeBlockId(), type: className, params: structuredClone(args) }];
  }
}

// A branch written as an unnamed Chain is that Chain's blocks; anything else
// (a block, a named Chain) is the branch's one item.
async function parseBranch(item: unknown, path: SpecPath, context: SpecParseContext): Promise<CompiledBlock[]> {
  const [className, args] = requireClassSpec(item, `Branch ${pathKey(path)}`);
  if (shortClassName(className) === CHAIN && !context.names.has(pathKey(path))) {
    return parseChildren(args, [...path, className], context);
  }
  return parseItem(item, path, context);
}

async function parseChildren(args: Params, path: SpecPath, context: SpecParseContext): Promise<CompiledBlock[]> {
  if (!Array.isArray(args.blocks)) throw new Error(`${CHAIN} at ${pathKey(path)} needs a "blocks" list.`);
  return parseBlockList(args.blocks, [...path, 'blocks'], context);
}

// Structural fingerprint of a compiled block list, ignoring the fresh ids
// every parse assigns - two occurrences of "the same content" should
// compare equal even though neither their block ids nor (for a Group) which
// node in the graph is asking will ever coincide. A Fold is purely a visual
// grouping with no semantic weight of its own - one saved model built by
// chaining blocks one at a time and another describing the same
// architecture with some of those blocks wrapped in a Fold must fingerprint
// identically, so Fold boundaries are spliced away here rather than
// compared as a distinguishing feature.
function fingerprintList(items: CompiledBlock[]): unknown[] {
  return items.flatMap((cb) => (cb.kind === 'fold' ? fingerprintList(cb.children) : [fingerprintOne(cb)]));
}

function fingerprintOne(cb: CompiledBlock): unknown {
  if (cb.kind === 'block') return { k: 'block', type: cb.type, params: cb.params };
  if (cb.kind === 'parallel') return { k: 'parallel', fuse: cb.fuse, branches: cb.branches.map(fingerprintList) };
  if (cb.kind === 'group') return { k: 'group', savedModelId: cb.savedModelId };
  // Unreachable via fingerprintList (which splices folds away before
  // getting here), kept only so this function stays total over CompiledBlock.
  return { k: 'fold', children: fingerprintList(cb.children) };
}

function sameContent(a: CompiledBlock[], b: CompiledBlock[]): boolean {
  return JSON.stringify(fingerprintList(a)) === JSON.stringify(fingerprintList(b));
}

// Order-independent equality of two option sets ({init: ...}).
function sameOptions(a: ModelOptions, b: ModelOptions): boolean {
  const canonical = (value: unknown): unknown =>
    value && typeof value === 'object' && !Array.isArray(value)
      ? Object.fromEntries(Object.entries(value as Record<string, unknown>).sort(([x], [y]) => x.localeCompare(y)).map(([k, v]) => [k, canonical(v)]))
      : value;
  return JSON.stringify(canonical(a)) === JSON.stringify(canonical(b));
}

// A named Chain whose name matches a saved model is adopted as a live Group
// reference to that model ONLY if its actual content (and options) also
// match - a name collision with different content stays a Fold instead of
// silently discarding what was actually typed/pasted in favor of some
// unrelated saved model. Network or compile failures while checking a
// candidate are treated the same as "no match": never blocks parsing on a
// hiccup, it just falls back to a Fold. A Fold is only a visual grouping and
// has nowhere to keep options, so a named InitScope that matches no saved
// group is an error.
async function adoptOrFold(name: string, children: CompiledBlock[], savedModels: ModelSummary[], options: ModelOptions): Promise<CompiledBlock> {
  const candidate = savedModels.find((model) => model.name === name);
  if (candidate) {
    try {
      const detail = await getReferencedModel(candidate.id);
      const detailNodes = deserializeNodes(detail.nodes, () => undefined);
      const detailEdges = deserializeEdges(detail.edges);
      const { compiled: detailCompiled, error } = await compileGraphAsync(detailNodes, detailEdges);
      const detailOptions = modelOptionsOf(detailNodes);
      if (!error && sameContent(children, detailCompiled) && sameOptions(options, detailOptions)) {
        return { kind: 'group', id: makeBlockId(), name, savedModelId: candidate.id, children: detailCompiled, options: detailOptions };
      }
    } catch {
      // Fall through to a Fold below.
    }
  }
  if (Object.keys(options).length > 0) {
    throw new Error(
      `The ${INIT_SCOPE} named "${name}" has its own options (${Object.keys(options).join(', ')}), but no saved model named "${name}" has the same blocks and options. ` +
        'Save it as a group and set them in its Model options.',
    );
  }
  return { kind: 'fold', id: makeBlockId(), name, children };
}
