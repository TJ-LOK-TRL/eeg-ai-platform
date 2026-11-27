import type { NodeProps } from 'reactflow';

import { SourceHandles } from '../../shared/flowHandles';
import type { BlockNodeData } from './types';

// The default init's function name, from 'name' or {name: {options}}.
function initName(init: unknown): string | null {
  if (typeof init === 'string') return init;
  if (init && typeof init === 'object' && !Array.isArray(init)) return Object.keys(init)[0] ?? null;
  return null;
}

// In the Model Editor its params are the model's options (see ModelOptions),
// in an Experiment the experiment's (its seed); a default init or a seed shows
// here, so it's visible without opening them.
export function StartNode({ data }: NodeProps<BlockNodeData>): JSX.Element {
  const init = initName(data.block?.params.init);
  const seed = data.block?.params.seed;
  return (
    <div className="start-node">
      Start
      {init && <span className="block-node__subtitle">init: {init}</span>}
      {seed !== undefined && <span className="block-node__subtitle">seed: {String(seed)}</span>}
      <SourceHandles />
    </div>
  );
}
