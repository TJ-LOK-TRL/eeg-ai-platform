import type { NodeProps } from 'reactflow';

import { SourceHandles, TargetHandles } from '../../shared/flowHandles';
import type { BlockNodeData } from './types';

export function MergeNode({ data, selected }: NodeProps<BlockNodeData>): JSX.Element {
  const { block, onDelete } = data;
  const fuse = String(block.params.fuse ?? 'concat');

  return (
    <div className={selected ? 'block-node block-node--merge block-node--selected' : 'block-node block-node--merge'}>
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
      <div className="block-node__merge-content">
        <span className="block-node__label">Merge</span>
        <span className="block-node__subtitle">fuse: {fuse}</span>
      </div>
      <SourceHandles />
    </div>
  );
}
