import * as YAML from 'yaml';

import type { IssuePathSegment } from './configIssues';
import { ENGINE_YAML_OPTIONS } from './engineYaml';

// The engine's raw specs as YAML, plus what the site keeps alongside them.
//
// A spec is the engine's ObjectBuilder form: {ClassName: {params}} nodes,
// '$name' context variables, '=...' expressions and '<Name>' class
// references. The site adds two things the engine never sees:
//   - names: a saved group or a fold is a Chain, whose name rides on a
//     '# group: <name>' comment above it in the YAML text;
//   - sources: which canvas node each part of the spec came from, so an
//     engine issue at a path can be pinned to that node.

export type SpecPath = IssuePathSegment[];

export interface SpecName {
  path: SpecPath;
  name: string;
}

// The part of the spec at `path` came from node `nodeId`. An issue below it
// is about that node; about one of its params when it is below paramsPath
// (the mapping holding the node's params: the param is the next segment),
// or about `param` when given (a value kept elsewhere, e.g. a grid key).
export interface SpecSource {
  path: SpecPath;
  nodeId: string;
  paramsPath?: SpecPath;
  param?: string;
}

// A spec with its names and sources, all paths relative to the spec itself.
export interface AnnotatedSpec<T = unknown> {
  spec: T;
  names: SpecName[];
  sources: SpecSource[];
}

const NAME_COMMENT = /^\s*group:\s*(.*\S)\s*$/;

export function nameComment(name: string): string {
  return ` group: ${name}`;
}

export function pathKey(path: SpecPath): string {
  return JSON.stringify(path);
}

// The same annotations, for a spec placed at `at` inside a larger one.
export function placeAnnotations<T>(annotated: AnnotatedSpec<unknown>, at: SpecPath, spec: T): AnnotatedSpec<T> {
  return {
    spec,
    names: annotated.names.map(({ path, name }) => ({ path: [...at, ...path], name })),
    sources: annotated.sources.map((source) => ({
      ...source,
      path: [...at, ...source.path],
      ...(source.paramsPath ? { paramsPath: [...at, ...source.paramsPath] } : {}),
    })),
  };
}

export function specYamlText(spec: unknown, names: SpecName[] = []): string {
  // A saved group used twice shares its params objects; written out in full
  // each time (the Refs view folds repeated groups into aliases on purpose).
  const doc = new YAML.Document(spec, { aliasDuplicateObjects: false, ...ENGINE_YAML_OPTIONS });
  for (const { path, name } of names) {
    const node = doc.getIn(path, true);
    if (YAML.isNode(node)) node.commentBefore = nameComment(name);
  }
  return doc.toString();
}

export interface ParsedSpecYaml {
  value: unknown;
  // Every '# group: <name>' comment, by the path of the node it sits above.
  names: Map<string, string>;
}

export function parseSpecYaml(text: string): ParsedSpecYaml {
  const doc = YAML.parseDocument(text);
  if (doc.errors.length > 0) throw doc.errors[0];
  moveListNamesToFirstItem(doc);
  const names = new Map<string, string>();
  collectNames(doc.contents, [], names);
  return { value: doc.toJS(), names };
}

// The name a '# group: <name>' comment gives the node below it: the
// comment's last line, right above the node (other lines are kept as text).
export function nameFromComment(comment: string | null | undefined): string | null {
  const match = comment ? NAME_COMMENT.exec(comment.split('\n').pop() ?? '') : null;
  return match ? match[1] : null;
}

// The parser hangs a comment written above a list's first item on the list
// itself, not on that item as it does for every later item:
//
//   blocks:
//     # group: EEGNet      <- the list's comment
//     - Chain: ...
//
// So a group written first in a list would lose its name. Move a name
// comment found on a list down to its first item, where specYamlText wrote it.
export function moveListNamesToFirstItem(doc: YAML.Document): void {
  YAML.visit(doc, {
    Seq(_key, node) {
      const [first] = node.items;
      if (nameFromComment(node.commentBefore) === null || !YAML.isNode(first) || first.commentBefore) return;
      first.commentBefore = node.commentBefore;
      node.commentBefore = undefined;
    },
  });
}

function collectNames(node: unknown, path: SpecPath, names: Map<string, string>): void {
  if (!YAML.isNode(node)) return;
  const name = nameFromComment(node.commentBefore);
  if (name !== null) names.set(pathKey(path), name);
  if (YAML.isSeq(node)) node.items.forEach((item, index) => collectNames(item, [...path, index], names));
  if (YAML.isMap(node)) {
    for (const pair of node.items) {
      const key = YAML.isScalar(pair.key) ? pair.key.value : pair.key;
      if (typeof key === 'string' || typeof key === 'number') collectNames(pair.value, [...path, key], names);
    }
  }
}

// ── Class specs ──────────────────────────────────────────────────────────────

export type Params = Record<string, unknown>;

export function classSpec(className: string, params: Params = {}): Record<string, Params> {
  return { [className]: params };
}

// {ClassName: {params}} -> [ClassName, params]; null for anything else.
// The engine also takes {ClassName: null} for a class without params.
export function asClassSpec(value: unknown): [string, Params] | null {
  if (!isRecord(value)) return null;
  const keys = Object.keys(value);
  if (keys.length !== 1) return null;
  const params = value[keys[0]];
  if (params !== null && params !== undefined && !isRecord(params)) return null;
  return [keys[0], { ...(params ?? {}) }];
}

export function requireClassSpec(value: unknown, what: string): [string, Params] {
  const spec = asClassSpec(value);
  if (!spec) throw new Error(`${what} must be {ClassName: {params}}.`);
  return spec;
}

// A class name as the engine matches it: the last part of a full name.
export function shortClassName(name: string): string {
  return name.slice(name.lastIndexOf('.') + 1);
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

// Two specs are the same when they are equal as JSON, whatever the order of
// each mapping's keys.
export function sameSpec(a: unknown, b: unknown): boolean {
  return JSON.stringify(canonicalSpec(a)) === JSON.stringify(canonicalSpec(b));
}

function canonicalSpec(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonicalSpec);
  if (isRecord(value)) return Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalSpec(value[key])]));
  return value;
}
