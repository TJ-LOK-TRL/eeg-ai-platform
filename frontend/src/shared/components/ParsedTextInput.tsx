import { useState } from 'react';

interface ParsedTextInputProps<T> {
  value: T;
  format: (value: T) => string;
  // undefined: the text does not parse (yet) - nothing is emitted.
  parse: (text: string) => T | undefined;
  onChange: (next: T) => void;
  placeholder?: string;
}

// A text input for a value that is not a string (a list, a JSON snippet).
// While it has focus it shows exactly what was typed and emits every
// parseable state; the value is only re-rendered through format() on blur.
// Rendering format(value) on every keystroke would rewrite the text under
// the cursor: '22,' parses to [22] and comes back as '22', swallowing the
// comma, and a half-typed '{' never parses so it would not appear at all.
export function ParsedTextInput<T>({ value, format, parse, onChange, placeholder }: ParsedTextInputProps<T>): JSX.Element {
  const [draft, setDraft] = useState<string | null>(null);
  return (
    <input
      type="text"
      className="param-row__input"
      value={draft ?? format(value)}
      placeholder={placeholder}
      onFocus={() => setDraft(format(value))}
      onChange={(event) => {
        setDraft(event.target.value);
        const parsed = parse(event.target.value);
        if (parsed !== undefined) onChange(parsed);
      }}
      onBlur={() => setDraft(null)}
    />
  );
}
