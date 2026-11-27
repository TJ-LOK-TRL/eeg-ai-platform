import { useState } from 'react';

import { ToggleChip } from '../../shared/components/ToggleChip';

interface SubjectPickerModalProps {
  candidateSubjects: number[];
  selectedSubjects: number[];
  onApply: (subjects: number[]) => void;
  onClose: () => void;
}

// Toggling straight against the live selection was awkward (subject 1 was
// on, clicking 2 gave you [1, 2] instead of just [2], so you'd then have to
// go back and turn 1 off) and doesn't scale to a dataset with dozens of
// subjects as an inline chip row. This keeps its own draft selection,
// seeded from whatever's currently loaded, and only commits it - one
// reload, not one per click - when Apply is pressed.
export function SubjectPickerModal({ candidateSubjects, selectedSubjects, onApply, onClose }: SubjectPickerModalProps): JSX.Element {
  const [draft, setDraft] = useState<Set<number>>(() => new Set(selectedSubjects));

  function toggle(subject: number): void {
    setDraft((prev) => {
      const next = new Set(prev);
      if (next.has(subject)) next.delete(subject);
      else next.add(subject);
      return next;
    });
  }

  function apply(): void {
    if (draft.size === 0) return;
    onApply([...draft].sort((a, b) => a - b));
    onClose();
  }

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal-panel subject-picker-modal" onClick={(event) => event.stopPropagation()}>
        <div className="modal-panel__header">
          <strong>Select subjects</strong>
          <button type="button" onClick={onClose}>
            close
          </button>
        </div>

        <div className="subject-picker-modal__bulk">
          <button type="button" className="subject-picker-modal__bulk-btn" onClick={() => setDraft(new Set(candidateSubjects))}>
            All
          </button>
          <button type="button" className="subject-picker-modal__bulk-btn" onClick={() => setDraft(new Set())}>
            None
          </button>
          <span className="subject-picker-modal__count">{draft.size} selected</span>
        </div>

        <div className="subject-picker-modal__chips">
          {candidateSubjects.map((subject) => (
            <ToggleChip key={subject} label={String(subject)} selected={draft.has(subject)} onClick={() => toggle(subject)} />
          ))}
        </div>

        <div className="modal-panel__footer">
          <button type="button" onClick={apply} disabled={draft.size === 0}>
            Apply
          </button>
        </div>
      </div>
    </div>
  );
}
