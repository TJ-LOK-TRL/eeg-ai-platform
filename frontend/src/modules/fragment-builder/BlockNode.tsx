import type { NodeProps } from 'reactflow';

import { SourceHandles, TargetHandles } from '../../shared/flowHandles';
import { blockLabel } from './blockLabel';
import type { BlockNodeData } from './types';

export function BlockNode({ data, selected }: NodeProps<BlockNodeData>): JSX.Element {
  const { block, onDelete } = data;
  const label = blockLabel(block);

  return (
    <div className={selected ? 'block-node block-node--selected' : 'block-node'}>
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
      <span className="block-node__label">{label}</span>
      <SourceHandles />
    </div>
  );
}
