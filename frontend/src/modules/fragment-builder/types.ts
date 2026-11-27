export interface ShapeTraceNode {
  name: string;
  in_shape: number[];
  out_shape: number[];
  children: ShapeTraceNode[];
}

export interface ShapeTraceResult {
  trace: ShapeTraceNode;
}

export interface FragmentBlockSpec {
  id: string;
  type: string;
  params: Record<string, unknown>;
}

// What applies to a saved model as a whole, written next to its blocks
// (e.g. init: a default weight initialisation for every layer in it) - held
// by its Start node, which every model and group has.
export type ModelOptions = Record<string, unknown>;

export interface BlockShape {
  in: number[];
  out: number[];
}

export interface BlockNodeData {
  block: FragmentBlockSpec;
  onDelete: (id: string) => void;
  // A Fold is a tag, not a separate node - a node carrying foldId/foldName
  // is a normal, always-present, always-real member of that named group.
  // Whether the group currently renders as one collapsed box or as all its
  // members individually is pure view state (see collapsedFoldIds on the
  // tab, and computeDisplayGraph in graph.ts) that never touches this data
  // or the compiled/YAML output - collapsing and expanding change nothing
  // about what the graph *is*, only how it's currently drawn.
  foldId?: string;
  foldName?: string;
}

// Every real CompiledBlock kind can additionally belong to a Fold - the
// tag survives compilation unchanged (see expandNode/compileBranchesAsync in
// graph.ts) so that regroupFolds can re-assemble consecutive same-foldId
// entries into a single named Chain in the YAML, regardless of whether that
// group happens to be shown collapsed or expanded right now.
interface Foldable {
  foldId?: string;
  foldName?: string;
}

export type CompiledBlock =
  | ({ kind: 'block' } & FragmentBlockSpec & Foldable)
  | ({ kind: 'parallel'; fuse: string; branches: CompiledBlock[][]; mergeId: string } & Foldable)
  // options: the referenced model's own (see ModelOptions), set when
  // compiling the graph; an InitScope applies them to this group's blocks only.
  | ({ kind: 'group'; id: string; name: string; savedModelId: number; children: CompiledBlock[]; options?: ModelOptions } & Foldable)
  // A purely visual, unsaved named grouping produced by regroupFolds - two
  // Fold entries that happen to share a name are entirely independent;
  // editing one never affects the other (unlike a Group, which is the same
  // saved model everywhere it's referenced).
  | { kind: 'fold'; id: string; name: string; children: CompiledBlock[] };
