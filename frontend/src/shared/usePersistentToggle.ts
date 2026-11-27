import { useState } from 'react';

// A boolean UI preference remembered in this browser (e.g. a collapsed
// section), shared by every account like the other pure UI preferences
// (see userStorage.ts). Storage can be unavailable - a private window,
// blocked site data - and the toggle then still works, just unremembered.
export function usePersistentToggle(key: string, initial: boolean): [boolean, () => void] {
  const [value, setValue] = useState<boolean>(() => {
    try {
      const raw: string | null = localStorage.getItem(key);
      return raw === null ? initial : raw === '1';
    } catch {
      return initial;
    }
  });

  function toggle(): void {
    const next = !value;
    setValue(next);
    try {
      localStorage.setItem(key, next ? '1' : '0');
    } catch {
      // Not remembered - see above.
    }
  }

  return [value, toggle];
}
