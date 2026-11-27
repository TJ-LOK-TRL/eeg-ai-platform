import { useEffect, useRef } from 'react';
import type { Edge, Node } from 'reactflow';

import type { FragmentContext } from '../../shared/api/fragment';
import { shapeTraceFragment } from '../../shared/api/fragment';
import { pollTask } from '../../shared/api/tasks';
import { compileGraphAsync, modelOptionsOf } from '../fragment-builder/graph';
import type { BlockNodeData, BlockShape, CompiledBlock, ShapeTraceNode, ShapeTraceResult } from '../fragment-builder/types';
import { fragmentModelSpec, isSingleItemBranch } from '../fragment-builder/yamlSync';
import type { BuilderTab } from './tabs';

// The engine's trace mirrors the spec's nesting (see fragment-builder/
// yamlSync.ts): one step per block, a Chain step per group or fold (an
// InitScope is transparent) and a Parallel step per fork, whose children are
// its branches - a branch of one item is that item's own step, a longer one
// a Chain. A group or fold gets its Chain's shape (its id is also its
// collapsed placeholder's), a fork's Merge the Parallel's.
function assignShapes(compiled: CompiledBlock[], steps: ShapeTraceNode[], out: Record<string, BlockShape>): void {
  compiled.forEach((cb, index) => assignShape(cb, steps[index], out));
}

function assignShape(cb: CompiledBlock, step: ShapeTraceNode | undefined, out: Record<string, BlockShape>): void {
  if (!step) return;
  const shape: BlockShape = { in: step.in_shape, out: step.out_shape };
  if (cb.kind === 'block') {
    out[cb.id] = shape;
  } else if (cb.kind === 'parallel') {
    out[cb.mergeId] = shape;
    cb.branches.forEach((branch, index) => {
      const branchStep = step.children[index];
      if (isSingleItemBranch(branch)) assignShape(branch[0], branchStep, out);
      else assignShapes(branch, branchStep?.children ?? [], out);
    });
  } else {
    out[cb.id] = shape;
    assignShapes(cb.children, step.children, out);
  }
}

function countCompiledBlocks(compiled: CompiledBlock[]): number {
  return compiled.reduce((total, cb) => {
    if (cb.kind === 'block') return total + 1;
    if (cb.kind === 'group' || cb.kind === 'fold') return total + countCompiledBlocks(cb.children);
    const branchCount = cb.branches.reduce((sum, branch) => sum + countCompiledBlocks(branch), 0);
    return total + branchCount + 1;
  }, 0);
}

// Debounced live shape-trace (fragment tabs only): the digital twin of the
// active tab's graph. Only the active tab re-traces on change; background
// tabs keep whatever they last computed until you switch back to them.
//
// activeNodesKey/activeEdgesKey are the page's structural signatures of the
// active graph (see BuilderPage) - keying off those instead of the raw
// arrays is what keeps ReactFlow's measurement churn from re-tracing.
export function useShapeTrace(
  activeTab: BuilderTab,
  activeTabId: string,
  activeNodesKey: string,
  activeEdgesKey: string,
  patchTab: (id: string, patch: Partial<BuilderTab>) => void,
): void {
  const traceDebounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const traceRequestIdRef = useRef<Map<string, number>>(new Map());
  const traceAbortRef = useRef<Map<string, AbortController>>(new Map());

  useEffect(() => {
    if (activeTab.kind !== 'fragment') return;
    const tabId = activeTabId;
    const tabNodes = activeTab.nodes;
    const tabEdges = activeTab.edges;
    const tabContext = activeTab.context;
    const traceAborts = traceAbortRef.current;

    if (traceDebounceRef.current) clearTimeout(traceDebounceRef.current);
    traceDebounceRef.current = setTimeout(() => {
      const controller = new AbortController();
      traceAborts.set(tabId, controller);
      void runShapeTrace(tabId, tabNodes, tabEdges, tabContext, controller.signal);
    }, 500);
    return () => {
      if (traceDebounceRef.current) clearTimeout(traceDebounceRef.current);
      const aborted = traceAborts.get(tabId);
      if (aborted) aborted.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeNodesKey, activeEdgesKey, activeTab.kind === 'fragment' ? activeTab.context : null, activeTabId]);

  async function runShapeTrace(
    tabId: string,
    tabNodes: Node<BlockNodeData>[],
    tabEdges: Edge[],
    tabContext: FragmentContext,
    signal: AbortSignal,
  ): Promise<void> {
    const { compiled, error: compileError } = await compileGraphAsync(tabNodes, tabEdges);
    if (signal.aborted) return;
    const nextRequestId = (traceRequestIdRef.current.get(tabId) ?? 0) + 1;
    traceRequestIdRef.current.set(tabId, nextRequestId);

    if (compileError) {
      patchTab(tabId, { traceStatus: 'error', traceMessage: compileError, traceDetails: '' });
      return;
    }
    if (compiled.length === 0) {
      patchTab(tabId, { traceStatus: 'idle', traceMessage: '', traceDetails: '', shapeById: {} });
      return;
    }

    patchTab(tabId, { traceStatus: 'computing' });
    try {
      // With the model's options, so the engine checks them too (e.g. an init name).
      const yamlConfig = fragmentModelSpec(compiled, modelOptionsOf(tabNodes)).spec;
      const { task_id } = await shapeTraceFragment({ yaml_config: yamlConfig, context: tabContext });
      const result = await pollTask<ShapeTraceResult>(task_id, { signal });
      if (traceRequestIdRef.current.get(tabId) !== nextRequestId) return;
      if (result.status === 'SUCCESS' && result.result) {
        const nextShapeById: Record<string, BlockShape> = {};
        assignShapes(compiled, result.result.trace.children, nextShapeById);
        const totalBlocks = countCompiledBlocks(compiled);
        patchTab(tabId, {
          shapeById: nextShapeById,
          traceStatus: 'done',
          traceMessage: `${totalBlocks} blocks, out_shape [${result.result.trace.out_shape.join(', ')}]`,
          traceDetails: '',
        });
      } else {
        patchTab(tabId, { traceStatus: 'error', traceMessage: result.error ?? 'Shape trace failed', traceDetails: result.traceback ?? '' });
      }
    } catch (err) {
      if (signal.aborted || traceRequestIdRef.current.get(tabId) !== nextRequestId) return;
      patchTab(tabId, { traceStatus: 'error', traceMessage: err instanceof Error ? err.message : 'Unknown error', traceDetails: '' });
    }
  }
}
