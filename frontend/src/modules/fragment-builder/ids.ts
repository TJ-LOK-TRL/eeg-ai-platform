export function makeId(prefix: string): string {
  return `${prefix}-${Math.random().toString(36).slice(2, 10)}`;
}

export function makeBlockId(): string {
  return makeId('block');
}

export function makeTabId(): string {
  return makeId('tab');
}
