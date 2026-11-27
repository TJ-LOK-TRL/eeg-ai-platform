import { Dropdown } from '../../shared/components/Dropdown';
import type { FragmentBlockSpec } from './types';

interface MergeEditPanelProps {
  block: FragmentBlockSpec;
  fuseOptions: string[];
  onChange: (updated: FragmentBlockSpec) => void;
  onClose: () => void;
}

export function MergeEditPanel({ block, fuseOptions, onChange, onClose }: MergeEditPanelProps): JSX.Element {
  const fuse = String(block.params.fuse ?? fuseOptions[0] ?? 'concat');
  // The currently-stored value might not be in the live list (e.g. a model
  // saved before a mode was added/renamed in the engine) - still show it so
  // the user isn't looking at a blank/wrong selection.
  const options = fuseOptions.includes(fuse) ? fuseOptions : [fuse, ...fuseOptions];

  return (
    <div className="block-edit-panel">
      <div className="block-edit-panel__header">
        <strong>Merge</strong>
        <button type="button" onClick={onClose}>
          close
        </button>
      </div>
      <p className="fragment-builder__message--muted">
        Combines every branch that connects into this block before continuing the chain.
      </p>
      <label>
        Fuse mode
        <Dropdown
          value={fuse}
          options={options.map((option) => ({ value: option, label: option }))}
          onChange={(next) => onChange({ ...block, params: { ...block.params, fuse: next } })}
        />
      </label>
    </div>
  );
}
