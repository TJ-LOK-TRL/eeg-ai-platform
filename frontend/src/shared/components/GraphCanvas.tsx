import { useCallback, useMemo, useRef } from 'react';
import ReactFlow, {
  Background,
  Controls,
  ReactFlowProvider,
  useReactFlow,
  type Connection,
  type Edge,
  type Node,
  type NodeTypes,
  type OnConnect,
  type OnEdgesChange,
  type OnNodesChange,
} from 'reactflow';

import type { AutoLayoutOrientation } from '../autoLayout';
import { pickEdgeSides } from '../edgeSides';
import { LAYOUT_GAP_X, LAYOUT_GAP_Y } from '../layoutSpacing';
import { RoutedEdge, ROUTED_EDGE_TYPE } from '../RoutedEdge';

interface GraphCanvasProps<TPayload> {
  tabId: string;
  nodes: Node[];
  edges: Edge[];
  nodeTypes: NodeTypes;
  // Which axis is this tab's main flow direction right now - see
  // routeEdgeHandles below. Defaults to 'horizontal', matching every
  // canvas's long-standing default (compiledToGraph/layoutChain, run on
  // every YAML paste, always lays out left-to-right).
  flowOrientation?: AutoLayoutOrientation;
  onNodesChange: OnNodesChange;
  onEdgesChange: OnEdgesChange;
  onConnect: OnConnect;
  // Refuses an edge while it is being drawn (shown as not connectable).
  isValidConnection?: (connection: Connection) => boolean;
  onNodeClick?: (event: React.MouseEvent, node: Node) => void;
  onNodeDoubleClick?: (event: React.MouseEvent, node: Node) => void;
  onNodeContextMenu?: (event: React.MouseEvent, node: Node) => void;
  onNodeDragStop?: (event: React.MouseEvent, node: Node) => void;
  onSelectionContextMenu?: (event: React.MouseEvent, nodes: Node[]) => void;
  onPaneContextMenu?: (event: React.MouseEvent | MouseEvent) => void;
  onPaneClick?: () => void;
  dragMimeType: string;
  onDropPayload: (payload: TPayload, point: { x: number; y: number }) => void;
  // Rendered as an absolutely-positioned overlay on top of the canvas
  // itself (see .fragment-builder__canvas) - for controls that belong to
  // this specific canvas (e.g. "collapse/expand all") rather than the
  // page's toolbar.
  children?: React.ReactNode;
}

// Every node exposes both a top/bottom and a left/right handle pair (see
// shared/flowHandles.tsx) - this picks which pair a given edge actually
// renders through, based on where the two connected nodes currently sit
// relative to each other and which axis is this tab's main flow direction
// (`orientation` - see GraphCanvasProps.flowOrientation) rather than
// anything stored on the edge itself.
//
// The default is always the main-axis pair (top/bottom for a vertical
// layout, left/right for horizontal) - a Parallel fork's branches can
// easily fan out *wider* on the cross axis than a single main-axis step is
// tall (five branches spread over several lanes, one fork-to-branch step),
// so picking whichever axis has the bigger raw delta would misroute those
// as "mostly sideways" even in a plain vertical layout, or "mostly
// downward" even in a plain horizontal one - it has no idea a graph even
// has an overall direction, just two points. Only when the two nodes sit
// at (near enough) the same position *along the main axis* - which only
// happens for genuinely same-row siblings, like a Fold's members laid out
// side by side by Auto-organize - does the cross-axis pair win instead, so
// that short lateral connection doesn't take the long way around through
// top/bottom (or left/right) either.
//
// Recomputed fresh from current positions every render (ignoring whatever
// sourceHandle/targetHandle a manual drag-connect may have recorded) so it
// never goes stale after a drag or another Auto-organize pass.
function routeEdgeHandles(edges: Edge[], nodes: Node[], orientation: AutoLayoutOrientation): Edge[] {
  const byId = new Map(nodes.map((node) => [node.id, node]));
  const mainGap = orientation === 'horizontal' ? LAYOUT_GAP_X : LAYOUT_GAP_Y;
  return edges.map((edge) => {
    const source = byId.get(edge.source);
    const target = byId.get(edge.target);
    if (!source || !target) return edge;
    const { sourceHandle, targetHandle } = pickEdgeSides(
      target.position.x - source.position.x,
      target.position.y - source.position.y,
      orientation,
      mainGap,
    );

    if (edge.sourceHandle === sourceHandle && edge.targetHandle === targetHandle) return edge;
    return { ...edge, sourceHandle, targetHandle };
  });
}

// Module-scope (not recreated per render, which ReactFlow warns is
// expensive) - the only edge type every canvas needs beyond ReactFlow's own
// built-in 'default' bezier. An edge only ever gets type ROUTED_EDGE_TYPE
// when Auto-organize's obstacle-avoiding pass (see shared/edgeRouting.ts)
// found it actually needs to bend around something; everything else keeps
// rendering as the plain default edge, same as before this existed.
const edgeTypes = { [ROUTED_EDGE_TYPE]: RoutedEdge };

// Shared by every ReactFlow-backed canvas in the app (Model Editor,
// Experiment, Preprocessing, ...): a tab gets its own ReactFlowProvider
// (keyed by tabId from the parent), not just its own <ReactFlow>. The
// provider owns ReactFlow's internal state store (measured node/handle
// positions, viewport); reusing one provider across tabs while only
// swapping the nodes/edges props let stale position data from a previous
// tab leak into a different tab's render (a floating edge with no matching
// node) and destabilized ReactFlow's internal reconciliation during drags.
// A fresh provider per tab guarantees a fresh store, no leftover state
// possible. Drag-and-drop-from-palette handling is generic over the
// payload type each canvas's own palette puts on the DataTransfer.
export function GraphCanvas<TPayload>(props: GraphCanvasProps<TPayload>): JSX.Element {
  return (
    <ReactFlowProvider key={props.tabId}>
      <GraphCanvasInner {...props} />
    </ReactFlowProvider>
  );
}

function GraphCanvasInner<TPayload>({
  nodes,
  edges,
  flowOrientation = 'horizontal',
  nodeTypes,
  onNodesChange,
  onEdgesChange,
  onConnect,
  isValidConnection,
  onNodeClick,
  onNodeDoubleClick,
  onNodeContextMenu,
  onNodeDragStop,
  onSelectionContextMenu,
  onPaneContextMenu,
  onPaneClick,
  dragMimeType,
  onDropPayload,
  children,
}: GraphCanvasProps<TPayload>): JSX.Element {
  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const reactFlowInstance = useReactFlow();
  const routedEdges = useMemo(() => routeEdgeHandles(edges, nodes, flowOrientation), [edges, nodes, flowOrientation]);

  const handleDragOver = useCallback((event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.dataTransfer.dropEffect = 'move';
  }, []);

  const handleDrop = useCallback(
    (event: React.DragEvent<HTMLDivElement>) => {
      event.preventDefault();
      const raw = event.dataTransfer.getData(dragMimeType);
      if (!raw) return;
      const payload = JSON.parse(raw) as TPayload;
      const bounds = wrapperRef.current?.getBoundingClientRect();
      if (!bounds) return;
      const point = reactFlowInstance.project({ x: event.clientX - bounds.left, y: event.clientY - bounds.top });
      onDropPayload(payload, point);
    },
    [reactFlowInstance, onDropPayload, dragMimeType],
  );

  return (
    <div className="fragment-builder__canvas" ref={wrapperRef} onDragOver={handleDragOver} onDrop={handleDrop}>
      <ReactFlow
        nodes={nodes}
        edges={routedEdges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onConnect={onConnect}
        isValidConnection={isValidConnection}
        onNodeClick={onNodeClick}
        onNodeDoubleClick={onNodeDoubleClick}
        onNodeContextMenu={onNodeContextMenu}
        onNodeDragStop={onNodeDragStop}
        onSelectionContextMenu={onSelectionContextMenu}
        onPaneContextMenu={onPaneContextMenu}
        onPaneClick={onPaneClick}
        deleteKeyCode={['Backspace', 'Delete']}
        panOnDrag={[1, 2]}
        selectionOnDrag
        fitView
      >
        <Background />
        <Controls />
      </ReactFlow>
      {children}
    </div>
  );
}
