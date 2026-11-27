import type { NodeProps } from 'reactflow';

import { SourceHandles, TargetHandles } from '../../shared/flowHandles';
import type { BlockNodeData } from './types';

// A Group's unsaved sibling - visually distinct (teal, dashed, no "stacked
// cards" shadow) precisely because it is NOT a live reference to anything
// outside this tab: two Folds sharing a name are independent, unlinked
// copies, unlike two Group nodes referencing the same saved model.
export function FoldNode({ data, selected }: NodeProps<BlockNodeData>): JSX.Element {
  const { block, onDelete } = data;

  return (
    <div className={selected ? 'block-node block-node--fold block-node--selected' : 'block-node block-node--fold'} title="Click to open, right-click to expand, double-click to rename">
      <TargetHandles />
      <button
        type="button"
        className="block-node__delete"
        onClick={(event) => {
          event.stopPropagation();
          onDelete(block.id);
        }}
        title="Delete block"
      >
        x
      </button>
      <span className="block-node__label">{block.type}</span>
      <SourceHandles />
    </div>
  );
}
