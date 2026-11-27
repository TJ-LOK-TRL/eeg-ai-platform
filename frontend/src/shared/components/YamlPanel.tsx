import { yaml } from '@codemirror/lang-yaml';
import { indentWithTab } from '@codemirror/commands';
import { oneDark } from '@codemirror/theme-one-dark';
import { EditorView, keymap } from '@codemirror/view';
import CodeMirror from '@uiw/react-codemirror';
import { useEffect, useRef, useState } from 'react';

import { toCompactYamlText } from '../yamlCompact';

interface YamlPanelProps {
  value: string;
  error: string;
  onChange: (text: string) => void;
  onFocus: () => void;
  onBlur: () => void;
  // Where the drag-to-resize handle sits, and which edge it therefore
  // represents. 'top' (the Builder's canvas-then-YAML-below layout) is the
  // boundary between the element above and this panel, so it's the default;
  // Benchmark's standalone side column has nothing above it, so it passes
  // 'bottom' to put the handle at the panel's own bottom edge instead.
  handlePosition?: 'top' | 'bottom';
  // Distinguishes this call site's remembered height in localStorage from
  // every other page that renders a YamlPanel - Builder and Benchmark each
  // pass their own id so dragging one's panel taller/shorter never resizes
  // the other's on next visit (see loadStoredHeight/handleDragEndRef).
  storageId: string;
}

// keymap.of([indentWithTab]) is what actually makes Tab indent instead of
// moving focus to the next control - CodeMirror deliberately leaves Tab
// unbound by default for the same accessibility reason a plain <textarea>
// does, so this is an explicit opt-in, not a given.
const EXTENSIONS = [yaml(), keymap.of([indentWithTab]), EditorView.lineWrapping];

const HEIGHT_STORAGE_PREFIX = 'eeg-site:yaml-panel-height:';
const DEFAULT_HEIGHT = 480;
const MIN_HEIGHT = 120;
const MAX_HEIGHT = 900;

function loadStoredHeight(storageId: string): number {
  try {
    const raw = localStorage.getItem(HEIGHT_STORAGE_PREFIX + storageId);
    const parsed = raw ? Number(raw) : NaN;
    return Number.isFinite(parsed) ? Math.min(MAX_HEIGHT, Math.max(MIN_HEIGHT, parsed)) : DEFAULT_HEIGHT;
  } catch {
    return DEFAULT_HEIGHT;
  }
}

// Shared by the Model Editor and Experiment canvases: a toggleable, editable
// mirror of whatever YAML the graph compiles to. The two-way sync logic
// (debounced apply on change, guarded reapply on blur) lives in each page
// since it's tied to that page's own compiler/tabs - this is just the panel.
export function YamlPanel({ value, error, onChange, onFocus, onBlur, handlePosition = 'top', storageId }: YamlPanelProps): JSX.Element {
  const [mode, setMode] = useState<'raw' | 'refs'>('raw');
  const [isFocused, setIsFocused] = useState<boolean>(false);
  // A snapshot, not a live transform of `value` - if it re-derived on every
  // keystroke, folding/unfolding anchors would reformat the text (and jump
  // the cursor) while the user is still typing. It only ever refreshes when
  // not focused, exactly mirroring the parent's own "don't touch the draft
  // while the user is actively editing it" rule for the raw YAML mirror.
  const [refsSnapshot, setRefsSnapshot] = useState<string>('');
  const [height, setHeight] = useState<number>(() => loadStoredHeight(storageId));

  useEffect(() => {
    if (mode !== 'refs' || isFocused) return;
    setRefsSnapshot(toCompactYamlText(value));
  }, [mode, value, isFocused]);

  // Drag state lives in refs, and the move/end handlers are created once
  // (via the useRef(fn) form, whose argument is only ever used on the first
  // render) so the exact same function identity is used to add and remove
  // the window listeners - if these were plain closures redeclared every
  // render, a re-render mid-drag (setHeight fires on every mousemove) would
  // make handleDragEnd try to remove a *different* function than the one
  // handleDragStart actually attached, leaking the listener.
  const heightRef = useRef<number>(height);
  useEffect(() => {
    heightRef.current = height;
  }, [height]);
  // handlePosition never actually changes for a given call site (Builder
  // always passes 'top', Benchmark always 'bottom'), but the move handler
  // below is captured once via useRef(fn) - see its own comment - so it
  // reads the current position through a ref rather than closing over the
  // prop directly, the same way it already does for height.
  const handlePositionRef = useRef(handlePosition);
  useEffect(() => {
    handlePositionRef.current = handlePosition;
  }, [handlePosition]);
  // Same reasoning as handlePositionRef - handleDragEndRef is created once
  // and reads this through a ref rather than closing over the prop.
  const storageIdRef = useRef(storageId);
  useEffect(() => {
    storageIdRef.current = storageId;
  }, [storageId]);
  const dragRef = useRef<{ startY: number; startHeight: number } | null>(null);

  const handleDragMoveRef = useRef((event: MouseEvent) => {
    if (!dragRef.current) return;
    // A 'top' handle is the boundary with whatever sits above the panel -
    // dragging up (smaller clientY) grows it. A 'bottom' handle is the
    // panel's own edge - dragging down (larger clientY) grows it instead.
    const delta =
      handlePositionRef.current === 'top' ? dragRef.current.startY - event.clientY : event.clientY - dragRef.current.startY;
    setHeight(Math.min(MAX_HEIGHT, Math.max(MIN_HEIGHT, dragRef.current.startHeight + delta)));
  });
  const handleDragEndRef = useRef(() => {
    dragRef.current = null;
    window.removeEventListener('mousemove', handleDragMoveRef.current);
    window.removeEventListener('mouseup', handleDragEndRef.current);
    try {
      localStorage.setItem(HEIGHT_STORAGE_PREFIX + storageIdRef.current, String(heightRef.current));
    } catch {
      // Quota exceeded, private browsing, etc. - remembering the chosen
      // height is a nicety, never worth surfacing an error for.
    }
  });

  useEffect(() => {
    const handleDragMove = handleDragMoveRef.current;
    const handleDragEnd = handleDragEndRef.current;
    return () => {
      window.removeEventListener('mousemove', handleDragMove);
      window.removeEventListener('mouseup', handleDragEnd);
    };
  }, []);

  function handleDragStart(event: React.MouseEvent): void {
    event.preventDefault();
    dragRef.current = { startY: event.clientY, startHeight: height };
    window.addEventListener('mousemove', handleDragMoveRef.current);
    window.addEventListener('mouseup', handleDragEndRef.current);
  }

  // Whatever the user types or pastes - compact-with-aliases or fully
  // expanded - flows straight back to the parent unchanged. Its own YAML
  // parser already resolves '&anchor'/'*alias' into the full content (that's
  // native YAML, not something this site invented), so editing in either
  // mode reaches the exact same graph once applied.
  const displayedValue = mode === 'refs' ? refsSnapshot : value;

  const resizeHandle = (
    <div className="yaml-panel__resize-handle" onMouseDown={handleDragStart} title="Drag to resize">
      <span className="yaml-panel__resize-grip" />
    </div>
  );

  return (
    <div className="fragment-builder__yaml-panel">
      {handlePosition === 'top' && resizeHandle}
      <button
        type="button"
        className={[
          'yaml-panel__mode-toggle',
          mode === 'refs' && 'yaml-panel__mode-toggle--active',
          handlePosition === 'top' && 'yaml-panel__mode-toggle--offset-top',
        ]
          .filter(Boolean)
          .join(' ')}
        onClick={() => setMode(mode === 'raw' ? 'refs' : 'raw')}
        title={
          mode === 'raw'
            ? 'Raw view (fully expanded) - click for Refs (repeated named groups folded into anchors)'
            : 'Refs view (repeated named groups folded into anchors) - click for Raw (fully expanded)'
        }
      >
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round">
          <path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71" />
          <path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71" />
        </svg>
      </button>
      <CodeMirror
        value={displayedValue}
        height={`${height}px`}
        theme={oneDark}
        extensions={EXTENSIONS}
        basicSetup={{ tabSize: 4, foldGutter: true }}
        onChange={onChange}
        onFocus={() => {
          setIsFocused(true);
          onFocus();
        }}
        onBlur={() => {
          setIsFocused(false);
          onBlur();
        }}
      />
      {handlePosition === 'bottom' && resizeHandle}
      {error && <p className="fragment-builder__message--error">{error}</p>}
    </div>
  );
}
