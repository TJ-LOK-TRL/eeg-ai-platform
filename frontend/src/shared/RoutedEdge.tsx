import { BaseEdge, type EdgeProps } from 'reactflow';

// Set on an edge only by Auto-organize's obstacle-avoiding pass (see
// shared/edgeRouting.ts) - never persisted (serializeEdges only keeps
// id/source/target) and never set by hand, so an edge silently reverts to
// ReactFlow's plain default (bezier) type the moment it's touched by
// anything other than the button that put it here (see BuilderPage's
// handleNodesChange, which drops it on any manual drag/add/remove).
export const ROUTED_EDGE_TYPE = 'routed';

export interface RoutedEdgeData {
  // The bend points Auto-organize's A* pass found necessary between this
  // edge's source and target - real canvas coordinates, source/target
  // themselves excluded (RoutedEdge always draws from/to ReactFlow's own
  // measured sourceX/Y and targetX/Y, so the line stays glued to the actual
  // handle even though the bends were computed against a snapshot of node
  // positions at the moment Auto-organize ran).
  points: { x: number; y: number }[];
}

// A straight-segment ("elbow") path through this edge's stored bend points
// instead of ReactFlow's default bezier curve - the whole point of routing
// an edge at all is to dodge something, and a smooth curve through the same
// bend points would just curve back into whatever it was routed around.
export function RoutedEdge({ id, sourceX, sourceY, targetX, targetY, data, style, markerEnd }: EdgeProps<RoutedEdgeData>): JSX.Element {
  const points = data?.points ?? [];
  const path = [
    `M ${sourceX},${sourceY}`,
    ...points.map((point) => `L ${point.x},${point.y}`),
    `L ${targetX},${targetY}`,
  ].join(' ');

  return <BaseEdge id={id} path={path} markerEnd={markerEnd} style={{ ...style, strokeLinejoin: 'round', strokeLinecap: 'round' }} />;
}
