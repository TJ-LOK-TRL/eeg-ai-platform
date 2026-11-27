import { Handle, Position } from 'reactflow';

// Every node that can receive/send an edge gets a handle on *both* of its
// relevant sides - top+left for target, bottom+right for source - always,
// regardless of how the canvas happens to be laid out right now. Which one
// an edge actually renders through is decided per-edge, dynamically, by
// GraphCanvas.routeEdgeHandles based on where the two connected nodes
// currently sit relative to each other: a mostly-vertical gap between them
// routes through top/bottom, a mostly-horizontal one through left/right.
// That's what lets a top-to-bottom Auto-organize connect its main chain via
// top/bottom while a Fold's members - laid out side by side in one row at
// the same level - still connect to each other via the short left/right
// path instead of a long loop down and back up. Static ids (never swapped
// based on some "current orientation" prop) also sidesteps a real ReactFlow
// gotcha: a Handle's measured attach point only updates on (re)mount, so a
// position that changed via props without remounting used to leave edges
// still routing from the old side even after the visible dot had moved.
export const TARGET_TOP_HANDLE = 'target-top';
export const TARGET_LEFT_HANDLE = 'target-left';
export const SOURCE_BOTTOM_HANDLE = 'source-bottom';
export const SOURCE_RIGHT_HANDLE = 'source-right';

export function TargetHandles(): JSX.Element {
  return (
    <>
      <Handle type="target" position={Position.Top} id={TARGET_TOP_HANDLE} />
      <Handle type="target" position={Position.Left} id={TARGET_LEFT_HANDLE} />
    </>
  );
}

export function SourceHandles(): JSX.Element {
  return (
    <>
      <Handle type="source" position={Position.Bottom} id={SOURCE_BOTTOM_HANDLE} />
      <Handle type="source" position={Position.Right} id={SOURCE_RIGHT_HANDLE} />
    </>
  );
}
