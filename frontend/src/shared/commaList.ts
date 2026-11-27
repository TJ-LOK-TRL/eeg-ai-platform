// Comma-separated lists typed into a ParsedTextInput.

export function splitCommaList(text: string): string[] {
  return text
    .split(',')
    .map((part) => part.trim())
    .filter((part) => part.length > 0);
}

// Tokens that are not numbers are dropped, so '1, 2, x' is [1, 2].
export function parseNumberList(text: string): number[] {
  return splitCommaList(text)
    .map(Number)
    .filter((n) => !Number.isNaN(n));
}

export function formatList(value: unknown): string {
  return Array.isArray(value) ? value.join(', ') : '';
}
