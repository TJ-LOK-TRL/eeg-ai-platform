import type { AutoLayoutOrientation } from './autoLayout';
import { SOURCE_BOTTOM_HANDLE, SOURCE_RIGHT_HANDLE, TARGET_LEFT_HANDLE, TARGET_TOP_HANDLE } from './flowHandles';

export type EdgeSide = 'top' | 'right' | 'bottom' | 'left';

export interface EdgeSideRouting {
  sourceHandle: string;
  targetHandle: string;
  sourceSide: EdgeSide;
  targetSide: EdgeSide;
}

// Which handle pair (and, geometrically, which side of each node) an edge
// between two points should route through - the single source of truth
// behind GraphCanvas's routeEdgeHandles (which side ReactFlow actually
// renders through) and shared/edgeRouting's obstacle-avoiding pathfinder
// (which side its search starts/ends from), so the two never disagree about
// where an edge leaves/enters a node. See routeEdgeHandles in
// shared/components/GraphCanvas.tsx for the full reasoning behind the
// "same row" special case.
export function pickEdgeSides(dx: number, dy: number, orientation: AutoLayoutOrientation, mainGap: number): EdgeSideRouting {
  const mainDelta = orientation === 'horizontal' ? dx : dy;
  const crossDelta = orientation === 'horizontal' ? dy : dx;
  const sameRow = Math.abs(mainDelta) < mainGap / 2 && crossDelta !== 0;

  if (orientation === 'horizontal') {
    return sameRow
      ? { sourceHandle: SOURCE_BOTTOM_HANDLE, targetHandle: TARGET_TOP_HANDLE, sourceSide: 'bottom', targetSide: 'top' }
      : { sourceHandle: SOURCE_RIGHT_HANDLE, targetHandle: TARGET_LEFT_HANDLE, sourceSide: 'right', targetSide: 'left' };
  }
  return sameRow
    ? { sourceHandle: SOURCE_RIGHT_HANDLE, targetHandle: TARGET_LEFT_HANDLE, sourceSide: 'right', targetSide: 'left' }
    : { sourceHandle: SOURCE_BOTTOM_HANDLE, targetHandle: TARGET_TOP_HANDLE, sourceSide: 'bottom', targetSide: 'top' };
}
