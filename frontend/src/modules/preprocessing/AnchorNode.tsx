import type { NodeProps } from 'reactflow';

import { SourceHandles } from '../../shared/flowHandles';
import type { BlockNodeData } from '../fragment-builder/types';

// Same visual as the Model Editor's Start (reuses .start-node), used for
// a pipeline's Recordings/Trials/Split anchors - fixed, non-deletable entry
// points, one per stage instead of one Start.
export function AnchorNode({ data }: NodeProps<BlockNodeData>): JSX.Element {
  return (
    <div className="start-node">
      {data.block.type}
      <SourceHandles />
    </div>
  );
}
