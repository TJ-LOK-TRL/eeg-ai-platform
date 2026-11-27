// localStorage for data that belongs to one account - open Builder tabs,
// the Benchmark draft - which hold ids of that account's saved records: two
// accounts signed in on the same browser must never see each other's.
// (Pure UI preferences - panel sizes, a collapsed sidebar - stay shared.)

function userKey(baseKey: string, userId: number): string {
  return `${baseKey}:user-${userId}`;
}

// The value stored for this user. The first time a user has nothing stored
// yet, a value left under the bare key (saved before accounts existed) is
// adopted by them and the bare key cleared - so work in progress from then
// isn't lost, and only ever ends up with one account.
export function readUserStorage(baseKey: string, userId: number): string | null {
  const key: string = userKey(baseKey, userId);
  const own: string | null = localStorage.getItem(key);
  if (own !== null) return own;
  const legacy: string | null = localStorage.getItem(baseKey);
  if (legacy !== null) {
    localStorage.setItem(key, legacy);
    localStorage.removeItem(baseKey);
  }
  return legacy;
}

export function writeUserStorage(baseKey: string, userId: number, value: string): void {
  localStorage.setItem(userKey(baseKey, userId), value);
}
