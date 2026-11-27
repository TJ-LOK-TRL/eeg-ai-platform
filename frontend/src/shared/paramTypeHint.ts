// Parses the Python type_hint strings the backend's generic_params()/
// dataclass_params() produce (e.g. "typing.Optional[collections.abc.Sequence[
// typing.Literal['eeg', 'eog']]]") into just enough structure to pick a
// sensible input control - full type-checking is not the goal, only:
// is it a list, is it optional, is it a closed set of choices (Literal), and
// what's the base scalar kind otherwise.

export type ParamBaseKind = 'literal' | 'float' | 'int' | 'str' | 'bool' | 'unknown';

export interface ParsedParamType {
  base: ParamBaseKind;
  isList: boolean;
  isOptional: boolean;
  choices: (string | number)[] | null;
}

const SEQUENCE_WRAPPERS = /^(?:collections\.abc\.Sequence|typing\.Sequence|typing\.List|list|typing\.Tuple|tuple)\[(.*)\]$/s;
const OPTIONAL_WRAPPER = /^typing\.Optional\[(.*)\]$/s;
const LITERAL_WRAPPER = /^typing\.Literal\[(.*)\]$/s;

function splitTopLevel(text: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let current = '';
  for (const char of text) {
    if (char === '[') depth += 1;
    if (char === ']') depth -= 1;
    if (char === ',' && depth === 0) {
      parts.push(current);
      current = '';
    } else {
      current += char;
    }
  }
  if (current.trim()) parts.push(current);
  return parts;
}

function parseLiteralChoice(raw: string): string | number {
  const trimmed = raw.trim();
  const quoted = trimmed.match(/^'(.*)'$/) ?? trimmed.match(/^"(.*)"$/);
  if (quoted) return quoted[1];
  const num = Number(trimmed);
  return Number.isNaN(num) ? trimmed : num;
}

export function parseTypeHint(hint: string): ParsedParamType {
  let rest = hint.trim();

  const optionalMatch = rest.match(OPTIONAL_WRAPPER);
  const isOptional = optionalMatch !== null;
  if (optionalMatch) rest = optionalMatch[1].trim();

  const seqMatch = rest.match(SEQUENCE_WRAPPERS);
  const isList = seqMatch !== null;
  if (seqMatch) rest = seqMatch[1].trim();

  const literalMatch = rest.match(LITERAL_WRAPPER);
  if (literalMatch) {
    const choices = splitTopLevel(literalMatch[1]).map(parseLiteralChoice);
    return { base: 'literal', isList, isOptional, choices };
  }

  if (rest === 'float') return { base: 'float', isList, isOptional, choices: null };
  if (rest === 'int') return { base: 'int', isList, isOptional, choices: null };
  if (rest === 'str') return { base: 'str', isList, isOptional, choices: null };
  if (rest === 'bool') return { base: 'bool', isList, isOptional, choices: null };
  return { base: 'unknown', isList, isOptional, choices: null };
}
