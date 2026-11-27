import type { NodeProps } from 'reactflow';

import { TargetHandles } from '../../shared/flowHandles';
import type { BlockNodeData } from './types';

export function EndNode({ data, selected }: NodeProps<BlockNodeData>): JSX.Element {
  const { block, onDelete } = data;

  return (
    <div
      className={selected ? 'end-node end-node--selected' : 'end-node'}
      title="Marks this graph as a complete, standalone architecture (not reusable as a Group)"
    >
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
      End
    </div>
  );
}
