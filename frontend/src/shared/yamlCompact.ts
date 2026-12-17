import * as YAML from 'yaml';

import { ENGINE_YAML_OPTIONS } from './engineYaml';
import { moveListNamesToFirstItem, nameFromComment } from './specYaml';

const ANCHOR_UNSAFE = /[^A-Za-z0-9_-]+/g;

function uniqueAnchor(name: string, used: Set<string>): string {
  const base = name.replace(ANCHOR_UNSAFE, '_') || 'group';
  let anchor = base;
  for (let n = 2; used.has(anchor); n++) anchor = `${base}_${n}`;
  used.add(anchor);
  return anchor;
}

// A purely cosmetic view over otherwise-identical YAML text: any named group
// (a Chain under a '# group: <name>' comment, see specYaml.ts) that repeats
// verbatim - same name and same content - gets a standard YAML anchor on its
// first occurrence and an alias on every later one. Two groups only fold
// together if they share both; parallel branches that happen to have equal
// content but no name are deliberately left alone, since folding them would
// hide that they're independent positions, not one shared reference. This
// never changes what the config *means* - YAML aliases resolve back into the
// exact same full content, so pasting this compact form back in round-trips
// perfectly.
export function toCompactYamlText(rawYamlText: string): string {
  try {
    const doc = YAML.parseDocument(rawYamlText, ENGINE_YAML_OPTIONS);
    if (doc.errors.length > 0) return rawYamlText;
    moveListNamesToFirstItem(doc);
    const firstByFingerprint = new Map<string, YAML.YAMLMap>();
    const anchors = new Set<string>();
    YAML.visit(doc, {
      Map(_key, node) {
        const name = nameFromComment(node.commentBefore);
        if (name === null) return undefined;
        const fingerprint = `${name}::${JSON.stringify(node.toJSON())}`;
        const first = firstByFingerprint.get(fingerprint);
        if (!first) {
          firstByFingerprint.set(fingerprint, node);
          return undefined;
        }
        if (!first.anchor) first.anchor = uniqueAnchor(name, anchors);
        const alias = doc.createAlias(first);
        alias.commentBefore = node.commentBefore;
        return alias;
      },
    });
    return doc.toString();
  } catch {
    // Not valid YAML right now (e.g. mid-edit) - just show it as-is rather
    // than erroring out of the toggle.
    return rawYamlText;
  }
}
