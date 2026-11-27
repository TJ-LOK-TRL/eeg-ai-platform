import type { Node } from 'reactflow';

// Shared "how far apart do two nodes typically sit" gaps - along whichever
// physical axis is wide (X, roughly a node's width + margin) vs short (Y,
// roughly a node's height + margin). Used both to actually lay nodes out
// (fragment-builder/graph.ts's SLOT_WIDTH/BRANCH_Y_GAP, shared/
// autoLayout.ts's GAP_X/GAP_Y) and to judge, per edge, whether two
// connected nodes are mostly stacked or mostly side by side (see
// GraphCanvas's routeEdgeHandles) - a single source of truth so the two
// concerns can't drift out of proportion with each other: routeEdgeHandles
// normalizes each edge's dx/dy by these same gaps before comparing them, so
// "one step sideways" and "one step down" read as equally far apart even
// though the raw pixel gaps themselves are very different sizes.
export const LAYOUT_GAP_X = 240;
export const LAYOUT_GAP_Y = 90;

const DEFAULT_NODE_WIDTH = 160;
const DEFAULT_NODE_HEIGHT = 56;

// Whichever width/height shows up most often among the given nodes - the
// "normal" size auto-layout's spacing (LAYOUT_GAP_X/Y above) is really
// tuned for, even though nothing here hardcodes what that size actually is.
function mostCommonMeasurement(nodes: Node[], pick: (node: Node) => number | null | undefined, fallback: number): number {
  const counts = new Map<number, number>();
  nodes.forEach((node) => {
    const value = pick(node);
    if (value === null || value === undefined) return;
    counts.set(value, (counts.get(value) ?? 0) + 1);
  });
  let best = fallback;
  let bestCount = 0;
  counts.forEach((count, value) => {
    if (count > bestCount) {
      bestCount = count;
      best = value;
    }
  });
  return best;
}

/**
 * Nudges every node's computed top-left position so its *center*, not the
 * corner, lands on the slot auto-layout gave it - different node *types*
 * render at genuinely different sizes (Start/End are narrower than a normal
 * block - see .start-node/.end-node vs .block-node in index.css), and
 * lining up their top-left corners instead visibly throws their centers
 * out of alignment on whichever axis siblings are meant to share.
 *
 * Deliberately reads each node's own *measured* width/height (ReactFlow
 * populates Node.width/height once a node actually renders - see
 * BuilderPage's handleNodesChange, which keeps 'dimensions' changes
 * flowing into the tab's own node state) rather than a hardcoded
 * per-type pixel table: the "normal" reference size is just whichever
 * width/height is most common among the nodes actually on this canvas.
 * That means a brand new node type introduced later, at some other size,
 * is centered correctly the very first time Auto-organize runs on it -
 * nothing here needs to be taught about it by name.
 */
export function centerNodesByMeasuredSize(
  positions: Map<string, { x: number; y: number }>,
  nodes: Node[],
): Map<string, { x: number; y: number }> {
  const byId = new Map(nodes.map((node) => [node.id, node]));
  const refWidth = mostCommonMeasurement(nodes, (node) => node.width, DEFAULT_NODE_WIDTH);
  const refHeight = mostCommonMeasurement(nodes, (node) => node.height, DEFAULT_NODE_HEIGHT);
  const centered = new Map<string, { x: number; y: number }>();
  positions.forEach((point, id) => {
    const node = byId.get(id);
    const width = node?.width ?? refWidth;
    const height = node?.height ?? refHeight;
    centered.set(id, { x: point.x + (refWidth - width) / 2, y: point.y + (refHeight - height) / 2 });
  });
  return centered;
}
