import type { Edge, Node } from 'reactflow';

import type { AutoLayoutOrientation } from './autoLayout';
import { type EdgeSide, pickEdgeSides } from './edgeSides';
import { LAYOUT_GAP_X, LAYOUT_GAP_Y } from './layoutSpacing';

const DEFAULT_NODE_WIDTH = 160;
const DEFAULT_NODE_HEIGHT = 56;

// Grid resolution for the obstacle-avoiding pass below - fine enough that a
// routed bend lands close to where a human would draw it, coarse enough
// that A* over a whole canvas' worth of cells stays fast enough to run
// synchronously from the Auto-organize button.
const CELL = 16;
// A* never treats anything as truly impassable (that risks no path existing
// at all, on a graph shape this code doesn't fully control) - obstacles
// just get expensive to cross, in the priority asked for: free space first,
// an already-routed edge next, a node only as a last resort. Crossing
// several already-routed edges only outweighs crossing one node past
// roughly (NODE_COST / LINE_COST) of them, which these canvases never
// approach in practice.
const FREE_COST = 1;
const LINE_COST = 8;
const NODE_COST = 60;
// Small bias toward fewer bends so ties between equally-cheap paths don't
// resolve into an arbitrary staircase - purely cosmetic.
const TURN_COST = 4;
// Keeps a routed line from hugging a node's border pixel-tight.
const NODE_PADDING = 8;
// Free margin around the canvas' own bounding box so a route can swing wide
// around the outside of everything when that's the only room left.
const CANVAS_MARGIN = Math.max(LAYOUT_GAP_X, LAYOUT_GAP_Y);
// Upper bound on grid cells - scales the cell size up for a very large
// canvas instead of letting A* run against an unbounded grid.
const MAX_CELLS = 200_000;

interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface RoutePoint {
  x: number;
  y: number;
}

function nodeRect(node: Node): Rect {
  return { x: node.position.x, y: node.position.y, width: node.width ?? DEFAULT_NODE_WIDTH, height: node.height ?? DEFAULT_NODE_HEIGHT };
}

function sidePoint(rect: Rect, side: EdgeSide): RoutePoint {
  switch (side) {
    case 'top':
      return { x: rect.x + rect.width / 2, y: rect.y };
    case 'bottom':
      return { x: rect.x + rect.width / 2, y: rect.y + rect.height };
    case 'left':
      return { x: rect.x, y: rect.y + rect.height / 2 };
    case 'right':
      return { x: rect.x + rect.width, y: rect.y + rect.height / 2 };
  }
}

// A dead-simple binary heap keyed by f-score - A* below never needs
// decrease-key, just "push a possibly-better route to a state" and "pop the
// cheapest known state so far", so stale duplicate entries are handled by
// skipping anything already in `closed` at pop time rather than removing
// them up front.
class MinHeap {
  private items: { f: number; key: number }[] = [];

  get size(): number {
    return this.items.length;
  }

  push(f: number, key: number): void {
    this.items.push({ f, key });
    let i = this.items.length - 1;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (this.items[parent].f <= this.items[i].f) break;
      [this.items[parent], this.items[i]] = [this.items[i], this.items[parent]];
      i = parent;
    }
  }

  pop(): { f: number; key: number } | undefined {
    const top = this.items[0];
    const last = this.items.pop();
    if (this.items.length > 0 && last) {
      this.items[0] = last;
      let i = 0;
      for (;;) {
        const left = i * 2 + 1;
        const right = i * 2 + 2;
        let smallest = i;
        if (left < this.items.length && this.items[left].f < this.items[smallest].f) smallest = left;
        if (right < this.items.length && this.items[right].f < this.items[smallest].f) smallest = right;
        if (smallest === i) break;
        [this.items[smallest], this.items[i]] = [this.items[i], this.items[smallest]];
        i = smallest;
      }
    }
    return top;
  }
}

// Cost field over the whole canvas: every cell starts at FREE_COST, and
// marking a rectangle (a node's own footprint, or - via markPath - a
// previously-routed edge's own corridor) just adds to whatever a cell
// already costs, so overlapping obstacles stack rather than clobber each
// other. Nothing here ever marks a cell as unreachable.
class RoutingGrid {
  readonly cols: number;
  readonly rows: number;
  readonly cell: number;
  private readonly originX: number;
  private readonly originY: number;
  private readonly cost: Float32Array;

  constructor(originX: number, originY: number, cols: number, rows: number, cell: number) {
    this.originX = originX;
    this.originY = originY;
    this.cols = cols;
    this.rows = rows;
    this.cell = cell;
    this.cost = new Float32Array(cols * rows).fill(FREE_COST);
  }

  index(col: number, row: number): number {
    return row * this.cols + col;
  }

  toCell(point: RoutePoint): { col: number; row: number } {
    const col = Math.min(this.cols - 1, Math.max(0, Math.round((point.x - this.originX) / this.cell)));
    const row = Math.min(this.rows - 1, Math.max(0, Math.round((point.y - this.originY) / this.cell)));
    return { col, row };
  }

  toPoint(col: number, row: number): RoutePoint {
    return { x: this.originX + col * this.cell, y: this.originY + row * this.cell };
  }

  markRect(rect: Rect, addCost: number): void {
    const minCol = Math.max(0, Math.floor((rect.x - NODE_PADDING - this.originX) / this.cell));
    const maxCol = Math.min(this.cols - 1, Math.ceil((rect.x + rect.width + NODE_PADDING - this.originX) / this.cell));
    const minRow = Math.max(0, Math.floor((rect.y - NODE_PADDING - this.originY) / this.cell));
    const maxRow = Math.min(this.rows - 1, Math.ceil((rect.y + rect.height + NODE_PADDING - this.originY) / this.cell));
    for (let row = minRow; row <= maxRow; row++) {
      for (let col = minCol; col <= maxCol; col++) {
        this.cost[this.index(col, row)] += addCost;
      }
    }
  }

  markPath(cells: { col: number; row: number }[], addCost: number): void {
    cells.forEach(({ col, row }) => {
      this.cost[this.index(col, row)] += addCost;
    });
  }

  costAt(col: number, row: number): number {
    return this.cost[this.index(col, row)];
  }
}

// N/E/S/W, indexed 0-3 - dirCode 4 means "no direction yet" (the search's
// own start state), used below to skip the turn penalty for a route's very
// first step.
const DIRS = [
  { dc: 0, dr: -1 },
  { dc: 1, dr: 0 },
  { dc: 0, dr: 1 },
  { dc: -1, dr: 0 },
];
const START_DIR = 4;

// Orthogonal (4-directional) A* over the shared cost grid, from `start` to
// `end`. State is (cell, direction-of-last-move) rather than just cell, so
// TURN_COST can bias the search toward long straight runs instead of an
// arbitrary staircase between equally-cheap cells - the grid is fully
// connected and every cell has a finite cost, so this always finds *a*
// path, just possibly one that crosses an edge or a node when nothing
// cheaper exists.
function findPath(grid: RoutingGrid, start: { col: number; row: number }, end: { col: number; row: number }): { col: number; row: number }[] {
  if (start.col === end.col && start.row === end.row) return [start];

  const startKey = grid.index(start.col, start.row) * 5 + START_DIR;
  const gScore = new Map<number, number>([[startKey, 0]]);
  const cameFrom = new Map<number, number>();
  const closed = new Set<number>();
  const heap = new MinHeap();

  const heuristic = (col: number, row: number): number => (Math.abs(col - end.col) + Math.abs(row - end.row)) * grid.cell * FREE_COST;
  heap.push(heuristic(start.col, start.row), startKey);

  let endKey: number | null = null;
  while (heap.size > 0) {
    const popped = heap.pop()!;
    if (closed.has(popped.key)) continue;
    closed.add(popped.key);

    const cellIndex = Math.floor(popped.key / 5);
    const fromDir = popped.key % 5;
    const col = cellIndex % grid.cols;
    const row = Math.floor(cellIndex / grid.cols);

    if (col === end.col && row === end.row) {
      endKey = popped.key;
      break;
    }

    const g = gScore.get(popped.key) ?? 0;
    DIRS.forEach((delta, dirCode) => {
      const nCol = col + delta.dc;
      const nRow = row + delta.dr;
      if (nCol < 0 || nCol >= grid.cols || nRow < 0 || nRow >= grid.rows) return;
      const nKey = grid.index(nCol, nRow) * 5 + dirCode;
      if (closed.has(nKey)) return;
      const turnPenalty = fromDir !== START_DIR && fromDir !== dirCode ? TURN_COST : 0;
      const tentativeG = g + grid.costAt(nCol, nRow) * grid.cell + turnPenalty;
      if (tentativeG < (gScore.get(nKey) ?? Infinity)) {
        gScore.set(nKey, tentativeG);
        cameFrom.set(nKey, popped.key);
        heap.push(tentativeG + heuristic(nCol, nRow), nKey);
      }
    });
  }

  if (endKey === null) return [start, end]; // grid is fully connected - shouldn't happen, but never leave an edge undrawn

  const path: { col: number; row: number }[] = [];
  let cursor: number | undefined = endKey;
  while (cursor !== undefined) {
    const cellIndex = Math.floor(cursor / 5);
    path.push({ col: cellIndex % grid.cols, row: Math.floor(cellIndex / grid.cols) });
    cursor = cameFrom.get(cursor);
  }
  return path.reverse();
}

// ReactFlow's own default-edge bezier math, replicated exactly (see
// @reactflow/core's getBezierPath/getControlWithCurvature/
// calculateControlOffset) - a bezier's control points bulge outward from
// each endpoint along its own handle's side, so the curve ReactFlow
// actually draws can drift into a node a straight line between the same
// two points would never have touched (or, going the other way, clear a
// node a straight line *would* have clipped). Predicting the real curve
// instead of approximating it with a straight line is what lets the check
// below answer "does this edge draw on top of something" precisely rather
// than just plausibly.
const BEZIER_CURVATURE = 0.25;

function bezierControlOffset(distance: number, curvature: number): number {
  if (distance >= 0) return 0.5 * distance;
  return curvature * 25 * Math.sqrt(-distance);
}

function bezierControlPoint(side: EdgeSide, x1: number, y1: number, x2: number, y2: number, curvature: number): RoutePoint {
  switch (side) {
    case 'left':
      return { x: x1 - bezierControlOffset(x1 - x2, curvature), y: y1 };
    case 'right':
      return { x: x1 + bezierControlOffset(x2 - x1, curvature), y: y1 };
    case 'top':
      return { x: x1, y: y1 - bezierControlOffset(y1 - y2, curvature) };
    case 'bottom':
      return { x: x1, y: y1 + bezierControlOffset(y2 - y1, curvature) };
  }
}

function cubicBezierPoint(t: number, p0: RoutePoint, c1: RoutePoint, c2: RoutePoint, p3: RoutePoint): RoutePoint {
  const mt = 1 - t;
  const a = mt * mt * mt;
  const b = 3 * mt * mt * t;
  const c = 3 * mt * t * t;
  const d = t * t * t;
  return { x: a * p0.x + b * c1.x + c * c2.x + d * p3.x, y: a * p0.y + b * c1.y + c * c2.y + d * p3.y };
}

function pointInRect(point: RoutePoint, rect: Rect): boolean {
  return (
    point.x >= rect.x - NODE_PADDING &&
    point.x <= rect.x + rect.width + NODE_PADDING &&
    point.y >= rect.y - NODE_PADDING &&
    point.y <= rect.y + rect.height + NODE_PADDING
  );
}

// Fine enough that a curve grazing a node's corner doesn't slip through
// between two samples; cheap enough that sampling every edge on the canvas
// against every node is still instant.
const CURVE_SAMPLES = 24;

// Whether ReactFlow's own default bezier curve for this edge - the exact
// curve it renders when left un-routed - passes clear of every *other*
// node (source/target themselves excluded, since the curve necessarily
// starts/ends flush against their own boundary). The common case (a
// fan-out/fan-in from one shared point, a plain sequential step, ...) has
// nothing in the way at all, and running A* on it anyway doesn't just
// waste work: markPath below would still shade that corridor in for
// whichever edge happens to route first, nudging every *other* edge
// sharing the same source or target away from a path that was never
// actually blocked. Skipping the search entirely for a clear edge - not
// just discarding an A* result that happened to come back straight - is
// what keeps a plain fan-out looking like ordinary default beziers instead
// of an unprompted zigzag.
function defaultCurveIsClear(
  rectsExcluding: { id: string; rect: Rect }[],
  sourceId: string,
  targetId: string,
  start: RoutePoint,
  end: RoutePoint,
  sourceSide: EdgeSide,
  targetSide: EdgeSide,
): boolean {
  const others = rectsExcluding.filter(({ id }) => id !== sourceId && id !== targetId);
  if (others.length === 0) return true;
  const c1 = bezierControlPoint(sourceSide, start.x, start.y, end.x, end.y, BEZIER_CURVATURE);
  const c2 = bezierControlPoint(targetSide, end.x, end.y, start.x, start.y, BEZIER_CURVATURE);
  for (let i = 0; i <= CURVE_SAMPLES; i++) {
    const point = cubicBezierPoint(i / CURVE_SAMPLES, start, c1, c2, end);
    if (others.some(({ rect }) => pointInRect(point, rect))) return false;
  }
  return true;
}

function isCollinear(a: RoutePoint, b: RoutePoint, c: RoutePoint): boolean {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x) === 0;
}

// Drops any waypoint that sits exactly between its neighbors on a straight
// run - an A* grid path naturally visits one point per cell, most of which
// are just "still going the same direction" and would otherwise turn every
// straight stretch into a dense, pointless string of collinear points.
function simplifyCollinear(points: RoutePoint[]): RoutePoint[] {
  if (points.length <= 2) return points;
  const simplified: RoutePoint[] = [points[0]];
  for (let i = 1; i < points.length - 1; i++) {
    if (isCollinear(simplified[simplified.length - 1], points[i], points[i + 1])) continue;
    simplified.push(points[i]);
  }
  simplified.push(points[points.length - 1]);
  return simplified;
}

/**
 * Auto-organize's obstacle-avoiding pass: for each edge, find a path from
 * its source node's boundary to its target node's boundary that prefers
 * (in order) free space, then an already-routed edge's own corridor, then a
 * node's own footprint - see the cost constants above. Only ever called
 * right when Auto-organize runs, against the positions it just computed;
 * never recomputed live off a drag (see BuilderPage's handleNodesChange,
 * which drops any route the moment a node it touches moves), so the rest of
 * the app can keep treating edges as plain, cheap ReactFlow default edges
 * the vast majority of the time.
 *
 * Returns only the edges that actually needed a bend - an edge whose direct
 * route was already clear keeps rendering as the ordinary default edge, so
 * "everything still looks like simple beziers" stays true for the common
 * case and this only touches the ones that would otherwise sit on top of
 * something.
 */
export function computeRoutedEdges(nodes: Node[], edges: Edge[], orientation: AutoLayoutOrientation): Map<string, RoutePoint[]> {
  const routes = new Map<string, RoutePoint[]>();
  if (nodes.length === 0 || edges.length === 0) return routes;

  const byId = new Map(nodes.map((node) => [node.id, node]));
  const rects = nodes.map(nodeRect);

  const minX = Math.min(...rects.map((r) => r.x)) - CANVAS_MARGIN;
  const minY = Math.min(...rects.map((r) => r.y)) - CANVAS_MARGIN;
  const maxX = Math.max(...rects.map((r) => r.x + r.width)) + CANVAS_MARGIN;
  const maxY = Math.max(...rects.map((r) => r.y + r.height)) + CANVAS_MARGIN;

  let cell = CELL;
  let cols = Math.max(1, Math.ceil((maxX - minX) / cell));
  let rows = Math.max(1, Math.ceil((maxY - minY) / cell));
  if (cols * rows > MAX_CELLS) {
    const scale = Math.sqrt((cols * rows) / MAX_CELLS);
    cell *= scale;
    cols = Math.max(1, Math.ceil((maxX - minX) / cell));
    rows = Math.max(1, Math.ceil((maxY - minY) / cell));
  }

  const grid = new RoutingGrid(minX, minY, cols, rows, cell);
  rects.forEach((rect) => grid.markRect(rect, NODE_COST));
  const rectsById = nodes.map((node, i) => ({ id: node.id, rect: rects[i] }));

  const mainGap = orientation === 'horizontal' ? LAYOUT_GAP_X : LAYOUT_GAP_Y;

  edges.forEach((edge) => {
    const source = byId.get(edge.source);
    const target = byId.get(edge.target);
    if (!source || !target) return;

    const { sourceSide, targetSide } = pickEdgeSides(
      target.position.x - source.position.x,
      target.position.y - source.position.y,
      orientation,
      mainGap,
    );
    const startPoint = sidePoint(nodeRect(source), sourceSide);
    const endPoint = sidePoint(nodeRect(target), targetSide);

    // The common case - ReactFlow's own default curve for this edge already
    // draws clear of everything else - skips A* entirely rather than
    // letting it find (and then mark, contaminating every other edge
    // fanning out of the same node) a "route" nobody needed. See
    // defaultCurveIsClear's own doc comment.
    if (defaultCurveIsClear(rectsById, edge.source, edge.target, startPoint, endPoint, sourceSide, targetSide)) return;

    const cellPath = findPath(grid, grid.toCell(startPoint), grid.toCell(endPoint));
    grid.markPath(cellPath, LINE_COST);

    const bends = simplifyCollinear(cellPath.map(({ col, row }) => grid.toPoint(col, row))).slice(1, -1);
    if (bends.length > 0) routes.set(edge.id, bends);
  });

  return routes;
}
