import { shortClassName } from '../../shared/specYaml';
import type { FragmentBlockSpec } from './types';

const REFERENCE = /^<(.+)>$/;

// What a block is called on the canvas: its class, or for a torch layer -
// a LayerBlock - the layer class it wraps ('<Conv1d>' -> 'Conv1d').
export function blockLabel(block: FragmentBlockSpec): string {
  const layerCls = block.params.layer_cls;
  const match = typeof layerCls === 'string' ? REFERENCE.exec(layerCls) : null;
  return match ? shortClassName(match[1]) : block.type;
}
