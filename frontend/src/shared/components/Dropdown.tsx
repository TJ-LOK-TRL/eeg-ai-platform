import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';

export interface DropdownOption<T extends string> {
  value: T;
  label: string;
  // A small trailing marker (e.g. a pulsing "live" dot) - purely visual.
  badge?: boolean;
}

interface DropdownProps<T extends string> {
  value: T;
  options: DropdownOption<T>[];
}

interface MenuPosition {
  top: number;
  left: number;
  width: number;
  openUpward: boolean;
}

// Matches .dropdown__menu's max-height - used only to decide whether there's
// realistically enough room below the trigger, not as an exact measurement
// (the menu itself may render shorter, which is fine either way).
const ESTIMATED_MENU_HEIGHT = 320;
const VIEWPORT_MARGIN = 8;

export function Dropdown<T extends string>({ value, options, onChange }: DropdownProps<T> & { onChange: (value: T) => void }): JSX.Element {
  const [isOpen, setIsOpen] = useState<boolean>(false);
  const [menuPosition, setMenuPosition] = useState<MenuPosition | null>(null);
  const triggerRef = useRef<HTMLDivElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const current = options.find((option) => option.value === value);

  function openMenu(): void {
    const rect = triggerRef.current?.getBoundingClientRect();
    if (!rect) {
      setIsOpen(true);
      return;
    }
    // A trigger near the bottom of the viewport (e.g. an "add" control at
    // the end of a long params list) would otherwise always get a menu
    // positioned below it - fine on paper, but with nothing below to see it
    // against, it renders past the bottom of the screen. Flip upward
    // whenever there's clearly more room above than below.
    const spaceBelow = window.innerHeight - rect.bottom;
    const openUpward = spaceBelow < ESTIMATED_MENU_HEIGHT && rect.top > spaceBelow;
    const menuWidth = Math.max(rect.width, 220);
    const left = Math.min(rect.left, window.innerWidth - menuWidth - VIEWPORT_MARGIN);
    setMenuPosition({
      top: openUpward ? rect.top - 4 : rect.bottom + 4,
      left: Math.max(left, VIEWPORT_MARGIN),
      width: rect.width,
      openUpward,
    });
    setIsOpen(true);
  }

  useEffect(() => {
    if (!isOpen) return;
    function handleClickOutside(event: MouseEvent): void {
      const target = event.target as Node;
      if (triggerRef.current?.contains(target)) return;
      if (menuRef.current?.contains(target)) return;
      setIsOpen(false);
    }
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, [isOpen]);

  useEffect(() => {
    // The menu is portaled to <body> and positioned in fixed coordinates
    // computed once at open time - rather than tracking every ancestor's
    // scroll to keep it glued to the trigger, just close it, matching how
    // native <select> menus behave when the page scrolls underneath them.
    // The capture-phase listener also fires for scrolling *inside* the
    // menu itself (e.g. the mouse wheel over a long options list), which
    // must NOT close it - only a scroll of some ancestor outside the menu
    // should.
    if (!isOpen) return;
    function handleScrollOrResize(event: Event): void {
      if (menuRef.current && event.target instanceof Node && menuRef.current.contains(event.target)) return;
      setIsOpen(false);
    }
    window.addEventListener('scroll', handleScrollOrResize, true);
    window.addEventListener('resize', handleScrollOrResize);
    return () => {
      window.removeEventListener('scroll', handleScrollOrResize, true);
      window.removeEventListener('resize', handleScrollOrResize);
    };
  }, [isOpen]);

  return (
    <div className="dropdown" ref={triggerRef}>
      <button type="button" className="dropdown__trigger" onClick={() => (isOpen ? setIsOpen(false) : openMenu())}>
        {current?.badge && <span className="dropdown__badge" />}
        {current?.label ?? 'Select...'}
        <span className="dropdown__caret">{isOpen ? '▴' : '▾'}</span>
      </button>
      {isOpen && menuPosition &&
        createPortal(
          <div
            className="dropdown__menu dropdown__menu--portal"
            ref={menuRef}
            style={{
              top: menuPosition.top,
              left: menuPosition.left,
              minWidth: menuPosition.width,
              transform: menuPosition.openUpward ? 'translateY(-100%)' : undefined,
            }}
          >
            {options.map((option) => (
              <button
                key={option.value}
                type="button"
                className={option.value === value ? 'dropdown__item dropdown__item--active' : 'dropdown__item'}
                onClick={() => {
                  onChange(option.value);
                  setIsOpen(false);
                }}
              >
                {option.badge && <span className="dropdown__badge" />}
                {option.label}
              </button>
            ))}
          </div>,
          document.body
        )}
    </div>
  );
}
