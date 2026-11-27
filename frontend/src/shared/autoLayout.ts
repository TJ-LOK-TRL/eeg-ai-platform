import type { Edge, Node } from 'reactflow';

import { LAYOUT_GAP_X, LAYOUT_GAP_Y } from './layoutSpacing';

export type AutoLayoutOrientation = 'vertical' | 'horizontal';

// Node spacing along whichever physical axis is in play - wide (roughly a
// node's width) along X, short (roughly a node's height) along Y. Reused for
// both "how far to the next level" and "how far to the next lane", whichever
// axis they land on once orientation decides which is which (see mainGap/
// crossGap below). Shared with fragment-builder/graph.ts's own layout and
// with GraphCanvas's edge-routing heuristic - see layoutSpacing.ts.
const GAP_X = LAYOUT_GAP_X;
const GAP_Y = LAYOUT_GAP_Y;

interface Cluster {
  id: string;
  memberIds: string[];
}

// A fold's members form a single-entry, single-file internal chain (see
// finishFoldSelection in fragment-builder/graph.ts) - this just walks that
// chain from whichever member has no internal predecessor, so the fold's
// members end up ordered the same way they'd read in the YAML. Any member
// left over (a shape that shouldn't occur, but this is a purely cosmetic
// re-layout, not a validator) is appended in whatever order it was found.
function orderClusterMembers(memberIds: string[], edges: Edge[]): string[] {
  if (memberIds.length <= 1) return memberIds;
  const memberSet = new Set(memberIds);
  const internalNext = new Map<string, string>();
  const hasInternalIncoming = new Set<string>();
  edges.forEach((edge) => {
    if (memberSet.has(edge.source) && memberSet.has(edge.target)) {
      internalNext.set(edge.source, edge.target);
      hasInternalIncoming.add(edge.target);
    }
  });
  const start = memberIds.find((id) => !hasInternalIncoming.has(id)) ?? memberIds[0];
  const ordered: string[] = [];
  const seen = new Set<string>();
  let current: string | undefined = start;
  while (current !== undefined && !seen.has(current)) {
    ordered.push(current);
    seen.add(current);
    current = internalNext.get(current);
  }
  memberIds.forEach((id) => {
    if (!seen.has(id)) ordered.push(id);
  });
  return ordered;
}

// Longest-path level per cluster (0 for a cluster with no cross-cluster
// predecessor), via a repeated-scan Kahn's algorithm - simple rather than
// asymptotically optimal, which is fine at the node counts a canvas
// realistically has. A cluster that never becomes "ready" is part of a cycle
// (a broken, mid-edit graph, e.g. an in-progress rewire) - rather than
// hanging forever, everything still unresolved is force-leveled one past
// the deepest level assigned so far, so even a temporarily-invalid graph
// still gets *some* layout instead of the button silently doing nothing.
function computeLevels(clusterIds: string[], clusterIn: Map<string, Set<string>>, firstIndex: Map<string, number>): Map<string, number> {
  const level = new Map<string, number>();
  const remaining = new Set(clusterIds);

  while (remaining.size > 0) {
    const ready = [...remaining]
      .filter((id) => [...clusterIn.get(id)!].every((pred) => !remaining.has(pred)))
      .sort((a, b) => firstIndex.get(a)! - firstIndex.get(b)!);

    if (ready.length === 0) {
      const fallback = (level.size === 0 ? -1 : Math.max(...level.values())) + 1;
      [...remaining]
        .sort((a, b) => firstIndex.get(a)! - firstIndex.get(b)!)
        .forEach((id) => level.set(id, fallback));
      break;
    }

    ready.forEach((id) => {
      const preds = [...clusterIn.get(id)!].filter((pred) => level.has(pred));
      level.set(id, preds.length === 0 ? 0 : Math.max(...preds.map((pred) => level.get(pred)!)) + 1);
      remaining.delete(id);
    });
  }

  return level;
}

/**
 * Generic auto-layout for any ReactFlow node/edge graph: a layered
 * (Sugiyama-style) DAG layout shared by every builder canvas (Model Editor,
 * Preprocessing, Experiment) instead of reimplemented per domain. A node's
 * "level" (position along the main flow direction) is its longest-path
 * distance from a root (any node with no incoming edge - Start, Global/
 * Split, or a not-yet-connected node all just fall out of that, no
 * domain-specific "what's a root" knowledge needed); its "lane" (position
 * along the cross axis) comes from a single barycenter pass ordering nodes
 * within a level by the average lane of their already-placed predecessors.
 *
 * Nodes sharing a non-empty `foldId` in their data (only ever set by the
 * Model Editor's Fold feature - see BlockNodeData in fragment-builder/
 * types.ts) are collapsed into one cluster for layering purposes, then
 * expanded back out as consecutive lanes at that cluster's single level -
 * i.e. side-by-side along the cross axis instead of each getting their own
 * level - which is also what makes a Parallel section's branches (which
 * never share a foldId) fall out as separate levels-in-parallel rather than
 * one line, without this file needing any notion of "fold", "parallel",
 * "Group" or "Start" at all. Domains that never set foldId (Preprocessing,
 * Experiment) degrade to a plain layered layout for free.
 *
 * `collapsedFoldIds` is who's currently rendered as a single placeholder
 * (see computeDisplayGraph in fragment-builder/graph.ts) - a collapsed
 * fold's hidden members must not claim a full member-count-wide span of
 * lanes for a row nobody sees spread out; they're placed on top of one
 * another at the single lane the placeholder itself occupies instead, so
 * the visible graph has no phantom gap where an invisible fold "would have"
 * fanned out. An *expanded* fold (same foldId, absent from this set) still
 * gets the side-by-side treatment above.
 */
export function computeAutoLayout(
  nodes: Node[],
  edges: Edge[],
  orientation: AutoLayoutOrientation,
  collapsedFoldIds?: ReadonlySet<string>,
): Map<string, { x: number; y: number }> {
  const positions = new Map<string, { x: number; y: number }>();
  if (nodes.length === 0) return positions;

  const mainGap = orientation === 'horizontal' ? GAP_X : GAP_Y;
  const crossGap = orientation === 'horizontal' ? GAP_Y : GAP_X;

  const nodeIndex = new Map(nodes.map((node, index) => [node.id, index]));
  const clusterIdByNode = new Map<string, string>();
  const clusters = new Map<string, Cluster>();

  nodes.forEach((node) => {
    const foldId = (node.data as { foldId?: string } | undefined)?.foldId;
    const clusterId = foldId ?? node.id;
    clusterIdByNode.set(node.id, clusterId);
    const existing = clusters.get(clusterId);
    if (existing) existing.memberIds.push(node.id);
    else clusters.set(clusterId, { id: clusterId, memberIds: [node.id] });
  });

  const clusterOut = new Map<string, Set<string>>();
  const clusterIn = new Map<string, Set<string>>();
  clusters.forEach((_, id) => {
    clusterOut.set(id, new Set());
    clusterIn.set(id, new Set());
  });
  edges.forEach((edge) => {
    const sourceCluster = clusterIdByNode.get(edge.source);
    const targetCluster = clusterIdByNode.get(edge.target);
    if (!sourceCluster || !targetCluster || sourceCluster === targetCluster) return;
    clusterOut.get(sourceCluster)!.add(targetCluster);
    clusterIn.get(targetCluster)!.add(sourceCluster);
  });

  const clusterFirstIndex = new Map<string, number>();
  clusters.forEach((cluster, id) => {
    clusterFirstIndex.set(id, Math.min(...cluster.memberIds.map((memberId) => nodeIndex.get(memberId) ?? 0)));
  });

  const level = computeLevels([...clusters.keys()], clusterIn, clusterFirstIndex);

  const levelToClusters = new Map<number, string[]>();
  level.forEach((lvl, id) => {
    if (!levelToClusters.has(lvl)) levelToClusters.set(lvl, []);
    levelToClusters.get(lvl)!.push(id);
  });

  const clusterCross = new Map<string, number>();
  const memberCross = new Map<string, number>();

  function barycenter(id: string): number {
    const preds = [...clusterIn.get(id)!].filter((pred) => clusterCross.has(pred));
    if (preds.length === 0) return clusterFirstIndex.get(id)!;
    return preds.reduce((sum, pred) => sum + clusterCross.get(pred)!, 0) / preds.length;
  }

  [...levelToClusters.keys()]
    .sort((a, b) => a - b)
    .forEach((lvl) => {
      const clusterIds = levelToClusters.get(lvl)!;
      const ordered = [...clusterIds].sort((a, b) => {
        const diff = barycenter(a) - barycenter(b);
        return diff !== 0 ? diff : clusterFirstIndex.get(a)! - clusterFirstIndex.get(b)!;
      });

      let cursor = 0;
      const centers: { id: string; center: number }[] = [];
      ordered.forEach((id) => {
        const memberIds = clusters.get(id)!.memberIds;
        const collapsed = memberIds.length > 1 && (collapsedFoldIds?.has(id) ?? false);
        const orderedMembers = collapsed ? memberIds : orderClusterMembers(memberIds, edges);
        const slotCount = collapsed ? 1 : orderedMembers.length;
        const start = cursor;
        if (collapsed) orderedMembers.forEach((memberId) => memberCross.set(memberId, start));
        else orderedMembers.forEach((memberId, i) => memberCross.set(memberId, start + i * crossGap));
        cursor += slotCount * crossGap;
        centers.push({ id, center: slotCount === 1 ? start : start + ((slotCount - 1) * crossGap) / 2 });
      });

      // Recenter this level around 0, keeping the whole layout roughly
      // symmetric around the main trunk regardless of how wide any one
      // level's fan-out gets.
      const shift = (cursor - crossGap) / 2;
      centers.forEach(({ id, center }) => clusterCross.set(id, center - shift));
      clusterIds.forEach((id) => {
        clusters.get(id)!.memberIds.forEach((memberId) => {
          const cross = memberCross.get(memberId);
          if (cross !== undefined) memberCross.set(memberId, cross - shift);
        });
      });
    });

  nodes.forEach((node) => {
    const clusterId = clusterIdByNode.get(node.id)!;
    const main = (level.get(clusterId) ?? 0) * mainGap;
    const cross = memberCross.get(node.id) ?? 0;
    positions.set(node.id, orientation === 'horizontal' ? { x: main, y: cross } : { x: cross, y: main });
  });

  return positions;
}

// Every node reachable, forward through the edges, from any of `rootIds` -
// used to split a tab's real graph into "the part that's actually wired
// into the flow" and "the rest" (blocks the user dropped but never
// connected to anything - see layoutStrandedAside) before laying either out.
export function reachableIds(nodes: Node[], edges: Edge[], rootIds: string[]): Set<string> {
  const nodeIds = new Set(nodes.map((node) => node.id));
  const outgoing = new Map<string, string[]>();
  edges.forEach((edge) => outgoing.set(edge.source, [...(outgoing.get(edge.source) ?? []), edge.target]));
  const seen = new Set<string>();
  const queue = rootIds.filter((id) => nodeIds.has(id));
  while (queue.length > 0) {
    const current = queue.shift()!;
    if (seen.has(current)) continue;
    seen.add(current);
    (outgoing.get(current) ?? []).forEach((next) => {
      if (!seen.has(next)) queue.push(next);
    });
  }
  return seen;
}

/**
 * Auto-organize is only ever meant to tidy up the graph the user is
 * actually building - a block dropped on the canvas but never wired to
 * Start (or Global/Split) isn't part of it, just parked there, and forcing
 * it into the same layered layout risks it landing right on top of (or
 * threading a lane through the middle of) content that IS part of the
 * flow. This lays that leftover set out on its own (still respecting
 * whatever connections exist *among* them) and then shifts the whole
 * cluster to sit in its own row below everything else, comfortably clear
 * of the main content's own footprint - mutates `mainPositions` in place,
 * adding one entry per stranded node.
 */
export function layoutStrandedAside(
  mainPositions: Map<string, { x: number; y: number }>,
  strandedNodes: Node[],
  strandedEdges: Edge[],
  orientation: AutoLayoutOrientation,
): void {
  if (strandedNodes.length === 0) return;
  const strandedPositions = computeAutoLayout(strandedNodes, strandedEdges, orientation);
  const asideGap = Math.max(GAP_X, GAP_Y) * 1.5;

  const mainValues = [...mainPositions.values()];
  const strandedValues = [...strandedPositions.values()];
  const strandedMinX = Math.min(...strandedValues.map((point) => point.x));
  const strandedMinY = Math.min(...strandedValues.map((point) => point.y));

  const offsetX = mainValues.length === 0 ? 0 : Math.min(...mainValues.map((point) => point.x)) - strandedMinX;
  const offsetY = mainValues.length === 0 ? 0 : Math.max(...mainValues.map((point) => point.y)) + asideGap - strandedMinY;

  strandedPositions.forEach((point, id) => mainPositions.set(id, { x: point.x + offsetX, y: point.y + offsetY }));
}
