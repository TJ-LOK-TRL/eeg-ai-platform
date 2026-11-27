import * as YAML from 'yaml';

// The YAML the site writes is the engine's own spec, meant to run in the engine as it is. The
// engine reads YAML with PyYAML's safe_load, which follows YAML 1.1: there, a number in exponent
// form is a number only with a decimal point and a signed exponent ('1.0e-08'). JavaScript and
// YAML 1.2 write 1e-8 with neither, which the engine would read as the string '1e-8'. Every YAML
// text the site writes for a spec takes ENGINE_YAML_OPTIONS, so that such a number gets the
// missing '.0' (and the exponent its sign) and means the same to the engine. Reading is
// unchanged: '1.0e-8' and '1e-8' both parse to the same number here.

const NUMBER_TAGS: ReadonlySet<string> = new Set(['tag:yaml.org,2002:int', 'tag:yaml.org,2002:float']);
const EXPONENT_WITHOUT_POINT = /^([-+]?\d+)[eE]([-+]?)(\d+)$/;

// A number as written, in a form both YAML 1.1 (the engine) and YAML 1.2 (the site) read as that number.
export function engineNumberText(text: string): string {
  const match = EXPONENT_WITHOUT_POINT.exec(text);
  if (match === null) return text;
  const [, mantissa, sign, digits] = match;
  return `${mantissa}.0e${sign || '+'}${digits}`;
}

function withEngineNumbers(tags: YAML.Tags): YAML.Tags {
  return tags.map((tag) => {
    if (typeof tag === 'string' || tag.collection !== undefined || !NUMBER_TAGS.has(tag.tag)) return tag;
    const stringify = tag.stringify;
    if (stringify === undefined) return tag;
    const scalarTag: YAML.ScalarTag = {
      ...tag,
      stringify: (item, ctx, onComment, onChompKeep) => engineNumberText(stringify(item, ctx, onComment, onChompKeep)),
    };
    return scalarTag;
  });
}

export const ENGINE_YAML_OPTIONS: YAML.SchemaOptions = { customTags: withEngineNumbers };
