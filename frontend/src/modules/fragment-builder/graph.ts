import type { Edge, Node } from 'reactflow';

import { getReferencedModel } from '../../shared/api/fragment';
import type { AutoLayoutOrientation } from '../../shared/autoLayout';
import { LAYOUT_GAP_X, LAYOUT_GAP_Y } from '../../shared/layoutSpacing';
import { makeBlockId } from './ids';
import type { BlockNodeData, CompiledBlock, FragmentBlockSpec, ModelOptions } from './types';

export const START_NODE_ID = 'start';

// ReactFlow reserves the node type name "group" for its own built-in
// nested/parent-node feature and ships default CSS for it (a dashed border +
// background via react-flow__node-group). Using "group" for our own node
// type collided with that and leaked ReactFlow's default box styling onto
// our node, so it is named groupRef instead.
export const GROUP_NODE_TYPE = 'groupRef';

// The synthetic node type used only for a *currently collapsed* Fold's
// display placeholder (see computeDisplayGraph) - never a real, persisted
// node. A Fold itself is a foldId/foldName tag carried by ordinary nodes
// (see BlockNodeData in types.ts), not a node type of its own.
export const FOLD_NODE_TYPE = 'foldRef';

export const SLOT_WIDTH = LAYOUT_GAP_X;
const BRANCH_Y_GAP = LAYOUT_GAP_Y;

export interface CompileResult {
  compiled: CompiledBlock[];
  error: string | null;
  // True only when the chain's terminal node is an explicit End block - a
  // deliberate marker that this is a complete, standalone architecture
  // rather than an open-ended fragment safe to embed as a reusable Group.
  isComplete: boolean;
}

/**
 * Resolve one visual node into its compiled form. A normal block resolves
 * to itself. A Group node is a live reference to a saved model: it is
 * fetched fresh and recursively compiled, so edits saved elsewhere are
 * picked up on the next compile. visitedModelIds guards against a group
 * that (directly or indirectly) references itself. Whatever Fold tag the
 * node carries rides along unchanged on the result - see regroupFolds,
 * which is what actually turns consecutive same-tag entries back into a
 * single named unit, once the whole chain has been walked.
 */
async function expandNode(
  node: Node<BlockNodeData>,
  visitedModelIds: Set<number>,
): Promise<{ block?: CompiledBlock; error?: string }> {
  const { foldId, foldName } = node.data;

  if (node.type !== GROUP_NODE_TYPE) {
    return { block: { kind: 'block', ...node.data.block, foldId, foldName } };
  }

  const savedModelId = Number(node.data.block.params.savedModelId);
  if (!Number.isFinite(savedModelId)) {
    return { error: `Group "${node.data.block.type}" has no saved model reference.` };
  }
  if (visitedModelIds.has(savedModelId)) {
    return { error: `Circular reference: "${node.data.block.type}" refers back to a group that contains it.` };
  }

  let detail;
  try {
    detail = await getReferencedModel(savedModelId);
  } catch (err) {
    return { error: `Failed to load group "${node.data.block.type}": ${err instanceof Error ? err.message : 'unknown error'}` };
  }

  const groupNodes = deserializeNodes(detail.nodes, () => undefined);
  const groupEdges = deserializeEdges(detail.edges);
  const nextVisited = new Set(visitedModelIds);
  nextVisited.add(savedModelId);
  const subResult = await compileGraphAsync(groupNodes, groupEdges, nextVisited);
  if (subResult.error) {
    return { error: `Inside group "${detail.name}": ${subResult.error}` };
  }

  return {
    block: { kind: 'group', id: node.id, name: detail.name, savedModelId, children: subResult.compiled, options: modelOptionsOf(groupNodes), foldId, foldName },
  };
}

// A graph's model options: its Start node's params.
export function modelOptionsOf(nodes: Node<BlockNodeData>[]): ModelOptions {
  return nodes.find((node) => node.id === START_NODE_ID)?.data.block.params ?? {};
}

/**
 * Compile the visual graph into the ordered/branch-aware block structure the
 * engine expects. A node with a single outgoing edge just continues the
 * chain. A node with 2+ outgoing edges opens a parallel section: each
 * outgoing edge starts one branch, and all branches must reconverge at the
 * same Merge block before the chain continues from there. A branch that
 * itself forks again (a Parallel nested inside another branch) is resolved
 * the same way, recursively - see walkBranch. Group nodes are resolved live
 * against the backend, recursively.
 */
export async function compileGraphAsync(
  nodes: Node<BlockNodeData>[],
  edges: Edge[],
  visitedModelIds: Set<number> = new Set(),
): Promise<CompileResult> {
  const byId = new Map(nodes.map((node) => [node.id, node]));
  const outgoing = new Map<string, string[]>();
  const incoming = new Map<string, string[]>();
  edges.forEach((edge) => {
    outgoing.set(edge.source, [...(outgoing.get(edge.source) ?? []), edge.target]);
    incoming.set(edge.target, [...(incoming.get(edge.target) ?? []), edge.source]);
  });

  const compiled: CompiledBlock[] = [];
  const visited = new Set<string>([START_NODE_ID]);
  let current = START_NODE_ID;
  let isComplete = false;

  for (;;) {
    const nexts = outgoing.get(current) ?? [];
    if (nexts.length === 0) break;

    if (nexts.length === 1) {
      const [nextId] = nexts;
      if (nextId === START_NODE_ID) return { compiled, error: 'A connection loops back to Start.', isComplete: false };
      if (visited.has(nextId)) {
        return { compiled, error: 'Cycle detected - a block connects back into an earlier block.', isComplete: false };
      }
      const node = byId.get(nextId);
      if (!node) return { compiled, error: 'Connection points to a block that no longer exists.', isComplete: false };
      if (node.type === 'merge') {
        return { compiled, error: 'A Merge block needs 2 or more incoming connections to combine.', isComplete: false };
      }
      if (node.type === 'end') {
        if ((outgoing.get(nextId) ?? []).length > 0) {
          return { compiled, error: 'The End block cannot have any outgoing connections.', isComplete: false };
        }
        visited.add(nextId);
        isComplete = true;
        current = nextId;
        continue;
      }
      const expanded = await expandNode(node, visitedModelIds);
      if (expanded.error || !expanded.block) {
        return { compiled, error: expanded.error ?? 'Failed to compile block.', isComplete: false };
      }
      compiled.push(expanded.block);
      visited.add(nextId);
      current = nextId;
      continue;
    }

    const branchResult = await compileBranchesAsync(nexts, byId, outgoing, incoming, visited, visitedModelIds);
    if (branchResult.error || !branchResult.parallel) {
      return { compiled, error: branchResult.error ?? 'Failed to compile parallel section.', isComplete: false };
    }
    compiled.push(branchResult.parallel);
    current = branchResult.parallel.mergeId;
  }

  const totalReal = nodes.filter((node) => node.id !== START_NODE_ID).length;
  if (visited.size - 1 !== totalReal) {
    return { compiled, error: `${totalReal - (visited.size - 1)} block(s) not connected to Start.`, isComplete: false };
  }

  return { compiled: regroupFolds(compiled), error: null, isComplete };
}

// Consecutive entries carrying the same foldId (set by expandNode/
// compileBranchesAsync from whatever tag their source node had) are
// re-assembled here into a single 'fold' unit, recursing into parallel
// branches and group/fold children so nesting works at any depth. This is
// what makes a Fold's collapsed/expanded *display* state a complete
// non-event for compilation: the same nodes compile to the same named
// Chain either way, since regrouping only ever looks
// at the foldId tag, never at whether the tab currently happens to be
// showing that region as one box or as all its members.
function regroupFolds(items: CompiledBlock[]): CompiledBlock[] {
  const result: CompiledBlock[] = [];
  let i = 0;
  while (i < items.length) {
    const item = items[i];
    const foldId = item.kind === 'fold' ? undefined : item.foldId;
    if (foldId) {
      const foldName = item.kind === 'fold' ? undefined : item.foldName;
      const runStart = i;
      for (; i < items.length; i++) {
        const next = items[i];
        if (next.kind === 'fold' || next.foldId !== foldId) break;
      }
      const run = items.slice(runStart, i).map(stripFoldTag);
      result.push({ kind: 'fold', id: foldId, name: foldName ?? 'Fold', children: regroupFolds(run) });
      continue;
    }
    result.push(regroupFoldsWithin(item));
    i++;
  }
  return result;
}

function stripFoldTag(cb: CompiledBlock): CompiledBlock {
  if (cb.kind === 'fold') return cb;
  const { foldId: _foldId, foldName: _foldName, ...rest } = cb;
  return rest as CompiledBlock;
}

// Recurse into a single already-not-fold-tagged item's own nested content
// (a parallel's branches, or a group/fold's children) so a Fold buried
// several levels deep still gets regrouped, not just ones at the top of the
// list regroupFolds is currently walking.
function regroupFoldsWithin(item: CompiledBlock): CompiledBlock {
  if (item.kind === 'parallel') return { ...item, branches: item.branches.map(regroupFolds) };
  if (item.kind === 'group') return { ...item, children: regroupFolds(item.children) };
  if (item.kind === 'fold') return { ...item, children: regroupFolds(item.children) };
  return item;
}

interface BranchCompileResult {
  parallel?: Extract<CompiledBlock, { kind: 'parallel' }>;
  error?: string;
}

interface WalkBranchResult {
  blocks?: CompiledBlock[];
  mergeId?: string;
  error?: string;
}

// Walks a single branch starting at `nodeId` until it reaches the branch's
// own converging Merge node, returning the compiled chain up to (not
// including) that Merge, plus the Merge's id. A fork encountered mid-branch
// (a node with 2+ outgoing edges) is itself a nested Parallel section -
// resolved via compileBranchesAsync exactly like the top-level chain walk in
// compileGraphAsync does, then continueBranch below picks the walk back up
// from wherever that nested Merge leads, so branches can nest arbitrarily
// deep.
async function walkBranch(
  nodeId: string,
  byId: Map<string, Node<BlockNodeData>>,
  outgoing: Map<string, string[]>,
  incoming: Map<string, string[]>,
  visited: Set<string>,
  visitedModelIds: Set<number>,
  branchSeen: Set<string>,
): Promise<WalkBranchResult> {
  const node = byId.get(nodeId);
  if (!node) return { error: 'Connection points to a block that no longer exists.' };
  if (node.type === 'merge') {
    return { blocks: [], mergeId: nodeId };
  }
  if (branchSeen.has(nodeId)) return { error: 'Cycle detected inside a parallel branch.' };
  branchSeen.add(nodeId);

  const expanded = await expandNode(node, visitedModelIds);
  if (expanded.error || !expanded.block) return { error: expanded.error ?? 'Failed to compile block.' };

  const rest = await continueBranch(outgoing.get(nodeId) ?? [], byId, outgoing, incoming, visited, visitedModelIds, branchSeen);
  if (rest.error || !rest.blocks || !rest.mergeId) return { error: rest.error ?? 'Failed to compile block.' };
  return { blocks: [expanded.block, ...rest.blocks], mergeId: rest.mergeId };
}

// Picks the branch walk back up from a set of successor ids - either the
// plain "what comes after the node walkBranch just expanded" case, or "what
// comes after a nested Parallel's Merge" once continueBranch itself resolves
// one. Deliberately separate from walkBranch: calling walkBranch directly on
// an already-resolved Merge id would just re-trigger its "this is where a
// branch ends" base case instead of continuing past it.
async function continueBranch(
  nextIds: string[],
  byId: Map<string, Node<BlockNodeData>>,
  outgoing: Map<string, string[]>,
  incoming: Map<string, string[]>,
  visited: Set<string>,
  visitedModelIds: Set<number>,
  branchSeen: Set<string>,
): Promise<WalkBranchResult> {
  if (nextIds.length === 0) return { error: 'A parallel branch must end at a Merge block.' };
  if (nextIds.length === 1) {
    return walkBranch(nextIds[0], byId, outgoing, incoming, visited, visitedModelIds, branchSeen);
  }

  const nested = await compileBranchesAsync(nextIds, byId, outgoing, incoming, visited, visitedModelIds);
  if (nested.error || !nested.parallel) return { error: nested.error ?? 'Failed to compile nested parallel section.' };
  const rest = await continueBranch(
    outgoing.get(nested.parallel.mergeId) ?? [],
    byId,
    outgoing,
    incoming,
    visited,
    visitedModelIds,
    branchSeen,
  );
  if (rest.error || !rest.blocks || !rest.mergeId) return { error: rest.error ?? 'Failed to compile nested parallel section.' };
  return { blocks: [nested.parallel, ...rest.blocks], mergeId: rest.mergeId };
}

async function compileBranchesAsync(
  branchStarts: string[],
  byId: Map<string, Node<BlockNodeData>>,
  outgoing: Map<string, string[]>,
  incoming: Map<string, string[]>,
  visited: Set<string>,
  visitedModelIds: Set<number>,
): Promise<BranchCompileResult> {
  const branches: CompiledBlock[][] = [];
  let mergeId: string | null = null;

  for (const startId of branchStarts) {
    const branchSeen = new Set<string>();
    const result = await walkBranch(startId, byId, outgoing, incoming, visited, visitedModelIds, branchSeen);
    if (result.error || !result.blocks || !result.mergeId) return { error: result.error ?? 'Failed to compile branch.' };
    if (mergeId === null) mergeId = result.mergeId;
    else if (mergeId !== result.mergeId) return { error: 'All branches of a parallel section must converge at the same Merge block.' };
    branches.push(result.blocks);
    branchSeen.forEach((id) => visited.add(id));
  }

  if (mergeId === null) {
    return { error: 'Parallel branches must converge at a Merge block.' };
  }
  const mergeIncoming = incoming.get(mergeId) ?? [];
  if (mergeIncoming.length !== branchStarts.length) {
    return { error: 'A Merge block must receive exactly one connection from each parallel branch.' };
  }
  visited.add(mergeId);

  const mergeNode = byId.get(mergeId);
  const fuse = String(mergeNode?.data.block.params.fuse ?? 'concat');

  return {
    parallel: { kind: 'parallel', fuse, branches, mergeId, foldId: mergeNode?.data.foldId, foldName: mergeNode?.data.foldName },
  };
}

// Its params are the model's options (see ModelOptions).
export function makeStartNode(options: ModelOptions = {}): Node<BlockNodeData> {
  return {
    id: START_NODE_ID,
    type: 'start',
    position: { x: 0, y: 0 },
    deletable: false,
    data: { block: { id: START_NODE_ID, type: 'Start', params: options }, onDelete: () => undefined },
  };
}

export interface GroupSelectionPrep {
  internalNodes: Node<BlockNodeData>[];
  internalEdges: Edge[];
  incomingBoundaryEdges: Edge[];
  outgoingBoundaryEdges: Edge[];
  error: string | null;
}

/**
 * Classify a selection's edges into internal (both ends selected) vs
 * boundary (crosses in or out) and validate it can become a single Group
 * node. Multiple entry points are fine - inside the new group they just
 * become Start fanning out, which the existing Parallel/Merge compiler
 * already knows how to validate (they must converge at a Merge, same as any
 * other branch). Multiple *exit* points are not supported: the engine has
 * no primitive for a block producing several genuinely separate outputs, so
 * that stays a hard error. Start and End are markers, not encapsulatable
 * blocks, so neither may be selected.
 */
export function prepareGroupSelection(
  nodes: Node<BlockNodeData>[],
  edges: Edge[],
  selectedIds: Set<string>,
): GroupSelectionPrep {
  const empty = { internalNodes: [], internalEdges: [], incomingBoundaryEdges: [], outgoingBoundaryEdges: [] };

  if (selectedIds.size === 0) {
    return { ...empty, error: 'Select at least one block first.' };
  }
  if (selectedIds.has(START_NODE_ID)) {
    return { ...empty, error: 'Start cannot be part of a group.' };
  }

  const internalNodes = nodes.filter((node) => selectedIds.has(node.id));
  if (internalNodes.some((node) => node.type === 'end')) {
    return { ...empty, error: 'The End block cannot be part of a group.' };
  }

  const internalEdges: Edge[] = [];
  const incomingBoundaryEdges: Edge[] = [];
  const outgoingBoundaryEdges: Edge[] = [];

  edges.forEach((edge) => {
    const sourceIn = selectedIds.has(edge.source);
    const targetIn = selectedIds.has(edge.target);
    if (sourceIn && targetIn) internalEdges.push(edge);
    else if (targetIn) incomingBoundaryEdges.push(edge);
    else if (sourceIn) outgoingBoundaryEdges.push(edge);
  });

  if (incomingBoundaryEdges.length === 0) {
    return { internalNodes, internalEdges, incomingBoundaryEdges, outgoingBoundaryEdges, error: 'Selection is not connected to the rest of the graph.' };
  }

  const exitSources = new Set(outgoingBoundaryEdges.map((edge) => edge.source));
  if (exitSources.size > 1) {
    return {
      internalNodes, internalEdges, incomingBoundaryEdges, outgoingBoundaryEdges,
      error: 'Selection has more than one exit point - the engine has no way to produce several separate outputs from one block.',
    };
  }

  return { internalNodes, internalEdges, incomingBoundaryEdges, outgoingBoundaryEdges, error: null };
}

/**
 * Wrap a selection's internal nodes/edges with a fresh Start, so it can be
 * validated and saved as a self-contained model exactly like any tab. One
 * synthetic Start -> target edge per original incoming boundary edge, so a
 * target that received 2 external inputs still receives 2 inputs here
 * (matters when that target is a Merge expecting a specific branch count).
 */
export function buildGroupSubgraph(
  internalNodes: Node<BlockNodeData>[],
  internalEdges: Edge[],
  incomingBoundaryEdges: Edge[],
): { nodes: Node<BlockNodeData>[]; edges: Edge[] } {
  const start = makeStartNode();
  const nodes = [start, ...internalNodes];
  const syntheticEntryEdges: Edge[] = incomingBoundaryEdges.map((edge, index) => ({
    id: `e-${START_NODE_ID}-${edge.target}-${index}`,
    source: START_NODE_ID,
    target: edge.target,
  }));
  const edges = [...internalEdges, ...syntheticEntryEdges];
  return { nodes, edges };
}

/**
 * Lay out a compiled block structure as a fresh visual graph: Start -> the
 * main trunk, with parallel sections fanning out into stacked branch rows
 * that reconverge at a synthesized Merge node before the trunk continues.
 * Groups render as a single collapsed node (their contents live in their
 * own tab, not inline). Used for the initial demo graph and whenever the
 * YAML panel is successfully re-parsed (flat YAML carries no layout of its
 * own, and never itself encodes group references - see yamlSync).
 */
// options: the model's own (held by Start). complete: close the chain with
// an End block, as a complete architecture rather than a reusable group.
export function compiledToGraph(
  compiled: CompiledBlock[],
  onDelete: (id: string) => void,
  { options = {}, complete = false }: { options?: ModelOptions; complete?: boolean } = {},
): { nodes: Node<BlockNodeData>[]; edges: Edge[] } {
  const nodes: Node<BlockNodeData>[] = [makeStartNode(options)];
  const edges: Edge[] = [];
  const { endId, endX } = layoutChain(compiled, START_NODE_ID, SLOT_WIDTH, 0, nodes, edges, onDelete);
  if (complete) {
    const end = makeEndNode({ x: endX, y: 0 }, onDelete);
    nodes.push(end);
    edges.push({ id: `e-${endId}-${end.id}`, source: endId, target: end.id });
  }
  return { nodes, edges };
}

// Lays out one chain of compiled blocks starting at (startX, y), linking
// each to whatever came before it (starting from startId). A 'parallel'
// entry fans out into stacked branch rows around its own y - each branch is
// just another call to this same function, so a branch that itself contains
// a nested 'parallel' recurses naturally instead of needing special-casing.
// A 'fold' entry is transparent: it lays its children out right here as
// real, individually-tagged nodes (tag applies only within this call, not
// into a nested parallel's own branches - those get their own tag, if any,
// from their own nested fold wrapper) rather than as a single node, so a
// freshly-parsed or freshly-adopted fold always starts out with real member
// nodes on the canvas - see collapsedFoldIds for how it then renders
// collapsed by default. Returns where the chain ended, so the caller can
// continue linking after it (a top-level continuation, or the point after a
// nested Parallel's Merge).
function layoutChain(
  items: CompiledBlock[],
  startId: string,
  startX: number,
  y: number,
  nodes: Node<BlockNodeData>[],
  edges: Edge[],
  onDelete: (id: string) => void,
  tag?: { foldId: string; foldName: string },
): { endId: string; endX: number } {
  let prevId = startId;
  let xCursor = startX;

  function link(id: string): void {
    edges.push({ id: `e-${prevId}-${id}`, source: prevId, target: id });
    prevId = id;
    xCursor += SLOT_WIDTH;
  }

  items.forEach((cb) => {
    if (cb.kind === 'block') {
      nodes.push({
        id: cb.id,
        type: 'block',
        position: { x: xCursor, y },
        data: { block: { id: cb.id, type: cb.type, params: cb.params }, onDelete, foldId: tag?.foldId, foldName: tag?.foldName },
      });
      link(cb.id);
      return;
    }

    if (cb.kind === 'group') {
      nodes.push({
        id: cb.id,
        type: GROUP_NODE_TYPE,
        position: { x: xCursor, y },
        data: {
          block: { id: cb.id, type: cb.name, params: { savedModelId: cb.savedModelId } },
          onDelete,
          foldId: tag?.foldId,
          foldName: tag?.foldName,
        },
      });
      link(cb.id);
      return;
    }

    if (cb.kind === 'fold') {
      const { endId, endX } = layoutChain(cb.children, prevId, xCursor, y, nodes, edges, onDelete, { foldId: cb.id, foldName: cb.name });
      prevId = endId;
      xCursor = endX;
      return;
    }

    // At least one slot past the fork even if every branch is empty, same
    // as the flat layout this replaced - otherwise the Merge would land
    // exactly on top of the fork point.
    let maxEndX = xCursor + SLOT_WIDTH;
    const branchEndIds: string[] = [];
    cb.branches.forEach((branch, branchIndex) => {
      const branchY = y + (branchIndex - (cb.branches.length - 1) / 2) * BRANCH_Y_GAP;
      const { endId, endX } = layoutChain(branch, prevId, xCursor, branchY, nodes, edges, onDelete);
      branchEndIds.push(endId);
      maxEndX = Math.max(maxEndX, endX);
    });

    nodes.push({
      id: cb.mergeId,
      type: 'merge',
      position: { x: maxEndX, y },
      data: { block: { id: cb.mergeId, type: 'Merge', params: { fuse: cb.fuse } }, onDelete, foldId: tag?.foldId, foldName: tag?.foldName },
    });
    branchEndIds.forEach((endId) => {
      edges.push({ id: `e-${endId}-${cb.mergeId}`, source: endId, target: cb.mergeId });
    });

    prevId = cb.mergeId;
    xCursor = maxEndX + SLOT_WIDTH;
  });

  return { endId: prevId, endX: xCursor };
}

function autoLayoutMainStep(orientation: AutoLayoutOrientation): number {
  return orientation === 'horizontal' ? SLOT_WIDTH : BRANCH_Y_GAP;
}

// Extra breathing room specifically between a Parallel's branches (on top
// of the normal cross-axis gap) - a short branch's edge into the Merge has
// to travel back across whatever's between its own lane and the trunk's,
// and with only the bare minimum gap that path reads as cutting straight
// through a longer sibling branch's own content instead of curving cleanly
// past it.
const BRANCH_GAP_MULTIPLIER = 1.0;

function autoLayoutCrossStep(orientation: AutoLayoutOrientation): number {
  return (orientation === 'horizontal' ? BRANCH_Y_GAP : SLOT_WIDTH) * BRANCH_GAP_MULTIPLIER;
}

function autoLayoutPoint(main: number, cross: number, orientation: AutoLayoutOrientation): { x: number; y: number } {
  return orientation === 'horizontal' ? { x: main, y: cross } : { x: cross, y: main };
}

// Positions-only twin of layoutChain above, generalized to run its main
// axis along Y instead of X for 'vertical' - the exact same pattern either
// way (each item consumes one step along the main axis; a Parallel's
// branches fan out along the cross axis around the fork's own position; an
// *expanded* Fold's children just keep consuming main-axis steps in place,
// no special casing - reading no differently from an ungrouped run of
// blocks here, same as in layoutChain), just rotated 90 degrees. This is
// the engine behind the Auto-organize button/menu (see BuilderPage's
// handleAutoLayout): unlike layoutChain, it never builds new nodes/edges -
// it only ever records a position for ids that already exist as real nodes
// on the canvas, so it can reposition the *current* graph instead of
// reconstructing it from scratch the way a freshly-parsed YAML does.
//
// A *collapsed* Fold (its id present in `collapsedFoldIds`) is the one
// exception to "no special casing" - but only for its own *direct* members
// (plain blocks/groups, and a directly-nested Parallel's own merge node):
// those are pinned to a single shared point and the main axis advances
// only one step total, because computeDisplayGraph is about to hide every
// one of them behind one placeholder anyway - laying them out as if
// individually visible would reserve a whole span of real estate for
// content nobody sees, stranding whatever comes after it. A directly-nested
// Parallel's *branches*, though, are recursed into normally rather than
// flattened along with everything else: a real node's foldId is always the
// *innermost* fold it was tagged with (see BlockNodeData in types.ts) - a
// named Chain X wrapping a named Chain Y in YAML never actually produces a
// node tagged with both, only Y - so content inside one of this fold's own
// branches only ever carries this fold's own tag when there's no more
// specific one, and a Parallel section's branches are exactly the shape
// that lets one exist: the fold tag YAML puts on the *whole* parallel
// block only actually lands on the real Merge node (see layoutChain's own
// 'parallel' case above), while each branch keeps whatever tag its own
// nested named Chain gave it. So this fold being collapsed says
// nothing about whether THEIRS is - computeDisplayGraph will decide their
// visibility independently, off their own foldId, regardless of this one's
// state, and they need their own real position (spread out, or pinned to
// their own point if collapsed) rather than being crushed into this one's.
function layoutCompiledPositions(
  items: CompiledBlock[],
  startId: string,
  mainStart: number,
  cross: number,
  orientation: AutoLayoutOrientation,
  positions: Map<string, { x: number; y: number }>,
  collapsedFoldIds: ReadonlySet<string>,
): { endId: string; mainEnd: number } {
  let prevId = startId;
  let main = mainStart;
  const step = autoLayoutMainStep(orientation);

  items.forEach((cb) => {
    if (cb.kind === 'block' || cb.kind === 'group') {
      positions.set(cb.id, autoLayoutPoint(main, cross, orientation));
      prevId = cb.id;
      main += step;
      return;
    }

    if (cb.kind === 'fold') {
      if (collapsedFoldIds.has(cb.id)) {
        // Where this fold's own direct members (see this function's own
        // doc comment) end up landing - starts at this fold's own main
        // position, but a directly-nested Parallel's real, independent
        // branch content (which needs its own true position - possibly
        // several steps' worth, if any of ITS branches aren't collapsed)
        // pushes it forward to right after that fork converges, same as an
        // ordinary un-folded Parallel's own Merge would land. Plain
        // block/group children never push it further themselves - they
        // have nothing of their own to reserve space for, so they just
        // pile up at whatever this fold's point currently is.
        let localMain = main;
        let lastId = prevId;
        const directIds: string[] = [];
        cb.children.forEach((child) => {
          if (child.kind === 'block' || child.kind === 'group') {
            directIds.push(child.id);
            lastId = child.id;
            return;
          }
          if (child.kind === 'parallel') {
            let maxMainEnd = localMain + step;
            child.branches.forEach((branch, branchIndex) => {
              const branchCross = cross + (branchIndex - (child.branches.length - 1) / 2) * autoLayoutCrossStep(orientation);
              const result = layoutCompiledPositions(branch, lastId, localMain, branchCross, orientation, positions, collapsedFoldIds);
              lastId = result.endId;
              maxMainEnd = Math.max(maxMainEnd, result.mainEnd);
            });
            directIds.push(child.mergeId);
            lastId = child.mergeId;
            localMain = maxMainEnd;
            return;
          }
          // A nested fold directly here shouldn't structurally occur (see
          // this function's own doc comment) but recurse rather than drop
          // it if it somehow does.
          const result = layoutCompiledPositions([child], lastId, localMain, cross, orientation, positions, collapsedFoldIds);
          lastId = result.endId;
          localMain = result.mainEnd;
        });
        const point = autoLayoutPoint(localMain, cross, orientation);
        directIds.forEach((id) => positions.set(id, point));
        prevId = lastId;
        main = localMain + step;
        return;
      }
      const result = layoutCompiledPositions(cb.children, prevId, main, cross, orientation, positions, collapsedFoldIds);
      prevId = result.endId;
      main = result.mainEnd;
      return;
    }

    // At least one slot past the fork even if every branch is empty, same
    // as layoutChain - otherwise the Merge would land exactly on the fork.
    let maxMainEnd = main + step;
    const branchEndIds: string[] = [];
    cb.branches.forEach((branch, branchIndex) => {
      const branchCross = cross + (branchIndex - (cb.branches.length - 1) / 2) * autoLayoutCrossStep(orientation);
      const result = layoutCompiledPositions(branch, prevId, main, branchCross, orientation, positions, collapsedFoldIds);
      branchEndIds.push(result.endId);
      maxMainEnd = Math.max(maxMainEnd, result.mainEnd);
    });

    positions.set(cb.mergeId, autoLayoutPoint(maxMainEnd, cross, orientation));
    prevId = cb.mergeId;
    main = maxMainEnd + step;
  });

  return { endId: prevId, mainEnd: main };
}

/**
 * Auto-organize for the Model Editor: reuses the exact same traversal
 * layoutChain already uses for laying out a freshly-parsed YAML (proven to
 * avoid edges crossing over each other, including through Parallel forks) -
 * this just repositions the graph's *existing* nodes instead of rebuilding
 * them, and can run that traversal along Y instead of X for a top-to-bottom
 * layout that follows the same pattern. `collapsedFoldIds` is who's
 * currently rendered as a single placeholder (see computeDisplayGraph) -
 * threaded through so a collapsed Fold's hidden members don't reserve space
 * nobody sees (see layoutCompiledPositions' own doc comment).
 */
export function computeCompiledAutoLayout(
  compiled: CompiledBlock[],
  orientation: AutoLayoutOrientation,
  collapsedFoldIds: ReadonlySet<string> = new Set(),
): Map<string, { x: number; y: number }> {
  const positions = new Map<string, { x: number; y: number }>();
  // Narrower/shorter node types (Start, End, ...) get centered against
  // their neighbors afterward, from their *actual measured* size - see
  // shared/layoutSpacing.ts's centerNodesByMeasuredSize, called by
  // BuilderPage right after this - so this only needs to place every node
  // on its logical grid slot, never caring what size any of them render at.
  positions.set(START_NODE_ID, autoLayoutPoint(0, 0, orientation));
  layoutCompiledPositions(compiled, START_NODE_ID, autoLayoutMainStep(orientation), 0, orientation, positions, collapsedFoldIds);
  return positions;
}

// An End block is a canvas-only "this is a complete architecture" marker -
// compileGraphAsync walks over it but never pushes it into the compiled
// tree (see its own 'end' case), so computeCompiledAutoLayout above never
// gives it a position at all. Called separately right after, to give it
// one anyway: one main-axis step past wherever its one allowed incoming
// connection ended up - same as any other single block would get.
export function positionEndNode(
  nodes: Node<BlockNodeData>[],
  edges: Edge[],
  positions: Map<string, { x: number; y: number }>,
  orientation: AutoLayoutOrientation,
): void {
  const endNode = nodes.find((node) => node.type === 'end');
  if (!endNode) return;
  const incoming = edges.find((edge) => edge.target === endNode.id);
  const sourcePos = incoming ? positions.get(incoming.source) : undefined;
  if (!sourcePos) return;
  const step = autoLayoutMainStep(orientation);
  positions.set(
    endNode.id,
    orientation === 'horizontal' ? { x: sourcePos.x + step, y: sourcePos.y } : { x: sourcePos.x, y: sourcePos.y + step },
  );
}

// Every foldId present among `nodes`, with its display name and member ids -
// the input to computeDisplayGraph, and to seeding a freshly-parsed graph's
// collapsedFoldIds (see yamlTextToCompiledAsync's caller).
export interface FoldGroup {
  foldId: string;
  foldName: string;
  memberIds: string[];
}

export function collectFoldGroups(nodes: Node<BlockNodeData>[]): FoldGroup[] {
  const byId = new Map<string, FoldGroup>();
  nodes.forEach((node) => {
    if (!node.data.foldId) return;
    const existing = byId.get(node.data.foldId);
    if (existing) existing.memberIds.push(node.id);
    else byId.set(node.data.foldId, { foldId: node.data.foldId, foldName: node.data.foldName ?? 'Fold', memberIds: [node.id] });
  });
  return [...byId.values()];
}

/**
 * Pure view transform: nodes/edges always carry the true, ungrouped
 * topology (a fold is just a foldId tag - see BlockNodeData) - this is
 * where "currently shown collapsed" actually turns into something
 * renderable, by swapping a collapsed group's member nodes for one
 * synthetic placeholder at their centroid and rerouting any edge that
 * touched a now-hidden member to the placeholder instead. Never mutates the
 * underlying graph and has no bearing on compilation (see regroupFolds) -
 * purely cosmetic, safe to recompute on every render.
 */
export function computeDisplayGraph(
  nodes: Node<BlockNodeData>[],
  edges: Edge[],
  collapsedFoldIds: ReadonlySet<string>,
  onDelete: (id: string) => void,
): { nodes: Node<BlockNodeData>[]; edges: Edge[] } {
  const groups = collectFoldGroups(nodes).filter((group) => collapsedFoldIds.has(group.foldId));
  if (groups.length === 0) return { nodes, edges };

  const byId = new Map(nodes.map((node) => [node.id, node]));
  const hiddenIds = new Set<string>();
  const placeholderIdByMember = new Map<string, string>();
  const placeholders: Node<BlockNodeData>[] = [];
  // A collapsed group's real members used to span minX..maxX (Auto-organize
  // horizontal) or minY..maxY (vertical - see computeCompiledAutoLayout,
  // which lets a Fold's members spread along either axis depending on
  // orientation) - replacing that whole span with one placeholder (roughly
  // one slot wide) leaves a gap on whichever axis it used to occupy.
  // shiftRegionsX/Y record how much to pull everything positioned after
  // that span back to close the gap, purely for display (see shiftedPoint
  // below) - the real, stored positions of those other nodes are never
  // touched. An axis with no spread at all (the common case: a fold's
  // members share the same position on it) needs no region - min for that
  // axis already equals every member's actual value.
  const shiftRegionsX: { max: number; shift: number }[] = [];
  const shiftRegionsY: { max: number; shift: number }[] = [];

  groups.forEach((group) => {
    const members = group.memberIds.map((id) => byId.get(id)).filter((node): node is Node<BlockNodeData> => !!node);
    if (members.length === 0) return;
    const minX = Math.min(...members.map((node) => node.position.x));
    const maxX = Math.max(...members.map((node) => node.position.x));
    const minY = Math.min(...members.map((node) => node.position.y));
    const maxY = Math.max(...members.map((node) => node.position.y));
    members.forEach((node) => {
      hiddenIds.add(node.id);
      placeholderIdByMember.set(node.id, group.foldId);
    });
    placeholders.push({
      id: group.foldId,
      type: FOLD_NODE_TYPE,
      // Anchored at the start of the span its members used to occupy on
      // each axis - the shift below then closes up the freed space right
      // after it, so it reads as "one slot" the same way any other single
      // block would. Recomputed fresh every render from wherever its
      // members currently sit - dragging it is still meaningful though, see
      // BuilderPage's handleNodesChange, which translates every member by
      // the same delta instead of trying to move this synthetic node itself.
      position: { x: minX, y: minY },
      data: { block: { id: group.foldId, type: group.foldName, params: {} }, onDelete },
    });
    // Whatever was originally positioned right after maxX/maxY should now
    // sit right after the placeholder's own slot instead - a rigid pull
    // back by the group's full former footprint on that axis. The
    // placeholder's own natural one-slot size then provides the gap to
    // whatever comes next, the same as it would after any single block.
    const shiftX = maxX - minX;
    if (shiftX > 0) shiftRegionsX.push({ max: maxX, shift: shiftX });
    const shiftY = maxY - minY;
    if (shiftY > 0) shiftRegionsY.push({ max: maxY, shift: shiftY });
  });

  function shiftedAxis(value: number, regions: { max: number; shift: number }[]): number {
    let total = 0;
    regions.forEach((region) => {
      if (region.max < value) total += region.shift;
    });
    return value - total;
  }

  function shiftedPoint(point: { x: number; y: number }): { x: number; y: number } {
    return { x: shiftedAxis(point.x, shiftRegionsX), y: shiftedAxis(point.y, shiftRegionsY) };
  }

  const displayNodes: Node<BlockNodeData>[] = placeholders.map((node) => ({
    ...node,
    position: shiftedPoint(node.position),
  }));

  nodes.forEach((node) => {
    if (hiddenIds.has(node.id)) return;
    const nextPosition = shiftedPoint(node.position);
    // Most nodes on a canvas with a collapsed Fold aren't downstream of it
    // at all and need no shift (nextPosition matches their own) - reusing
    // the exact same object for those instead of a fresh spread keeps their
    // identity stable across re-renders that don't actually move anything,
    // which ReactFlow's own reconciliation relies on to avoid re-measuring
    // nodes that haven't changed.
    const unchanged = nextPosition.x === node.position.x && nextPosition.y === node.position.y;
    displayNodes.push(unchanged ? node : { ...node, position: nextPosition });
  });

  const seenEdgeIds = new Set<string>();
  const displayEdges: Edge[] = [];
  edges.forEach((edge) => {
    const source = placeholderIdByMember.get(edge.source) ?? edge.source;
    const target = placeholderIdByMember.get(edge.target) ?? edge.target;
    if (source === target) return; // fully internal to one collapsed group - nothing to show
    const id = `e-${source}-${target}`;
    if (seenEdgeIds.has(id)) return; // multiple internal endpoints collapsing onto the same outer pair
    seenEdgeIds.add(id);
    // Reuse the original edge object when routing didn't actually change it
    // (the common case: no boundary rerouting involved) instead of always
    // spreading a fresh one, for the same identity-stability reason the
    // nodes above avoid it - one less thing feeding ReactFlow a "this
    // changed" signal on every recompute when nothing really did.
    displayEdges.push(source === edge.source && target === edge.target && id === edge.id ? edge : { id, source, target });
  });

  return { nodes: displayNodes, edges: displayEdges };
}

export function blockSpecsToCompiled(blocks: FragmentBlockSpec[]): CompiledBlock[] {
  return blocks.map((block) => ({ kind: 'block', ...block }));
}

export function makeBlockNode(
  type: string,
  params: Record<string, unknown>,
  position: { x: number; y: number },
  onDelete: (id: string) => void,
): Node<BlockNodeData> {
  const id = makeBlockId();
  return { id, type: 'block', position, data: { block: { id, type, params }, onDelete } };
}

export function makeMergeNode(position: { x: number; y: number }, onDelete: (id: string) => void): Node<BlockNodeData> {
  const id = makeBlockId();
  return { id, type: 'merge', position, data: { block: { id, type: 'Merge', params: { fuse: 'concat' } }, onDelete } };
}

export function makeEndNode(position: { x: number; y: number }, onDelete: (id: string) => void): Node<BlockNodeData> {
  const id = makeBlockId();
  return { id, type: 'end', position, data: { block: { id, type: 'End', params: {} }, onDelete } };
}

export function makeGroupNode(
  savedModelId: number,
  name: string,
  position: { x: number; y: number },
  onDelete: (id: string) => void,
): Node<BlockNodeData> {
  const id = makeBlockId();
  return { id, type: GROUP_NODE_TYPE, position, data: { block: { id, type: name, params: { savedModelId } }, onDelete } };
}

/**
 * Tag a selection's internal nodes as a new Fold - a Group's unsaved,
 * local sibling. This never removes or adds a single node/edge: folding is
 * purely "give these nodes a shared foldId/foldName", so collapsing and
 * expanding it afterward (see computeDisplayGraph) is a pure view toggle,
 * never a data change, and the compiled/YAML output is identical either
 * way. Reuses prepareGroupSelection's boundary classification, but is
 * stricter about it: unlike a Group (which can synthesize a Start fanning
 * out to several distinct entry points for its own saved subgraph), a Fold
 * has no such trick available, so it only accepts a selection with a single
 * point of entry (use "Group selected blocks" for anything that needs more
 * than that).
 */
export async function finishFoldSelection(
  nodes: Node<BlockNodeData>[],
  edges: Edge[],
  selectedIds: Set<string>,
  name: string,
): Promise<{ nodes: Node<BlockNodeData>[]; foldId: string | null; error: string | null }> {
  const prep = prepareGroupSelection(nodes, edges, selectedIds);
  if (prep.error) return { nodes, foldId: null, error: prep.error };

  const entryTargets = new Set(prep.incomingBoundaryEdges.map((edge) => edge.target));
  if (entryTargets.size > 1) {
    return { nodes, foldId: null, error: 'A fold can only have one entry point - select a single contiguous chain (use "Group selected blocks" for a selection with multiple entries).' };
  }
  if (prep.internalNodes.some((node) => node.data.foldId)) {
    return { nodes, foldId: null, error: "One of the selected blocks is already part of a fold - expand or ungroup it first." };
  }

  const { nodes: subNodes, edges: subEdges } = buildGroupSubgraph(prep.internalNodes, prep.internalEdges, prep.incomingBoundaryEdges);
  const { error: compileError } = await compileGraphAsync(subNodes, subEdges);
  if (compileError) return { nodes, foldId: null, error: `Can't fold this selection: ${compileError}` };

  const foldId = makeBlockId();
  const internalIds = new Set(prep.internalNodes.map((node) => node.id));
  const taggedNodes = nodes.map((node) =>
    internalIds.has(node.id) ? { ...node, data: { ...node.data, foldId, foldName: name } } : node,
  );

  return { nodes: taggedNodes, foldId, error: null };
}

// Permanently removes a Fold tag from all its members - unlike collapsing
// (a view-only toggle), this is a real data change: those nodes go back to
// being plain, ungrouped members with no memory of ever having been folded.
export function ungroupFold(nodes: Node<BlockNodeData>[], foldId: string): Node<BlockNodeData>[] {
  return nodes.map((node) =>
    node.data.foldId === foldId ? { ...node, data: { ...node.data, foldId: undefined, foldName: undefined } } : node,
  );
}

/**
 * Duplicate a set of nodes/edges with fresh ids and an offset - the copy/paste
 * primitive. Unlike a Group, this is a one-time duplication: the clone has
 * no live link back to where it was copied from.
 */
export function cloneGraph(
  nodes: Node<BlockNodeData>[],
  edges: Edge[],
  offset: { x: number; y: number },
  onDelete: (id: string) => void,
): { nodes: Node<BlockNodeData>[]; edges: Edge[] } {
  const idMap = new Map<string, string>();
  nodes.forEach((node) => idMap.set(node.id, makeBlockId()));

  const clonedNodes: Node<BlockNodeData>[] = nodes.map((node) => {
    const newId = idMap.get(node.id)!;
    return {
      ...node,
      id: newId,
      position: { x: node.position.x + offset.x, y: node.position.y + offset.y },
      data: { block: { ...node.data.block, id: newId }, onDelete },
      selected: false,
    };
  });

  const clonedEdges: Edge[] = edges.flatMap((edge) => {
    const newSource = idMap.get(edge.source);
    const newTarget = idMap.get(edge.target);
    if (!newSource || !newTarget) return [];
    // Suffixed with the original edge's own id in case two edges ever share
    // the same source/target pair - source+target alone would collide.
    return [{ id: `e-${newSource}-${newTarget}-${edge.id}`, source: newSource, target: newTarget }];
  });

  return { nodes: clonedNodes, edges: clonedEdges };
}

// ── Persistence (de)serialization ────────────────────────────────────────────
// Node.data.onDelete is a function and is not meaningful across a save/load
// round trip, so it is dropped on the way out and re-attached on the way in.

export function serializeNodes(nodes: Node<BlockNodeData>[]): Record<string, unknown>[] {
  return nodes.map((node) => ({
    id: node.id,
    type: node.type,
    position: node.position,
    blockType: node.data.block.type,
    params: node.data.block.params,
    ...(node.data.foldId ? { foldId: node.data.foldId, foldName: node.data.foldName } : {}),
  }));
}

export function deserializeNodes(
  raw: Record<string, unknown>[],
  onDelete: (id: string) => void,
): Node<BlockNodeData>[] {
  return raw.map((entry) => {
    const id = String(entry.id);
    const rawType = entry.type;
    // 'group' accepted for backward compatibility with models saved before
    // the node type was renamed to GROUP_NODE_TYPE to avoid colliding with
    // ReactFlow's own reserved 'group' node type. A persisted 'foldRef' can
    // only be from this feature's short-lived first version (a real,
    // separate placeholder node, since replaced by the foldId tag below) -
    // there's no reasonable reconstruction for it, so it just falls back to
    // a plain block rather than crashing.
    const nodeType =
      rawType === 'start' || rawType === 'merge' || rawType === 'end'
        ? rawType
        : rawType === 'group' || rawType === GROUP_NODE_TYPE
          ? GROUP_NODE_TYPE
          : 'block';
    const position = entry.position as { x: number; y: number };
    const blockType = String(entry.blockType ?? 'Start');
    const params = (entry.params as Record<string, unknown> | undefined) ?? {};
    const foldId = typeof entry.foldId === 'string' ? entry.foldId : undefined;
    const foldName = typeof entry.foldName === 'string' ? entry.foldName : undefined;
    return { id, type: nodeType, position, data: { block: { id, type: blockType, params }, onDelete, foldId, foldName } };
  });
}

export function serializeEdges(edges: Edge[]): Record<string, unknown>[] {
  return edges.map((edge) => ({ id: edge.id, source: edge.source, target: edge.target }));
}

export function deserializeEdges(raw: Record<string, unknown>[]): Edge[] {
  return raw.map((entry) => ({
    id: String(entry.id),
    source: String(entry.source),
    target: String(entry.target),
  }));
}
