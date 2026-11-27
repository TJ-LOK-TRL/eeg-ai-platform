import type { NodeProps } from 'reactflow';

import { SourceHandles, TargetHandles } from '../../shared/flowHandles';
import type { BlockNodeData } from './types';

export function GroupNode({ data, selected }: NodeProps<BlockNodeData>): JSX.Element {
  const { block, onDelete } = data;

  return (
    <div
      className={selected ? 'block-node block-node--group block-node--selected' : 'block-node block-node--group'}
      title="Double-click to open"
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
      <span className="block-node__label">{block.type}</span>
      <SourceHandles />
    </div>
  );
}
