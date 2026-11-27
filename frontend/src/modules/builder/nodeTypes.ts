import type { NodeTypes } from 'reactflow';

import { CatalogRefNode } from '../experiment/CatalogRefNode';
import { PREPROCESSING_REF_NODE_TYPE } from '../experiment/graph';
import { CATALOG_REF_KINDS } from '../experiment/types';
import { BlockNode } from '../fragment-builder/BlockNode';
import { EndNode } from '../fragment-builder/EndNode';
import { FoldNode } from '../fragment-builder/FoldNode';
import { FOLD_NODE_TYPE, GROUP_NODE_TYPE } from '../fragment-builder/graph';
import { GroupNode } from '../fragment-builder/GroupNode';
import { MergeNode } from '../fragment-builder/MergeNode';
import { StartNode } from '../fragment-builder/StartNode';
import { AnchorNode } from '../preprocessing/AnchorNode';

// Every node type any of the 3 tab kinds can put on the one shared canvas.
export const NODE_TYPES: NodeTypes = {
  block: BlockNode,
  start: StartNode,
  merge: MergeNode,
  end: EndNode,
  [GROUP_NODE_TYPE]: GroupNode,
  [FOLD_NODE_TYPE]: FoldNode,
  recordings: AnchorNode,
  trials: AnchorNode,
  split: AnchorNode,
  [PREPROCESSING_REF_NODE_TYPE]: GroupNode,
  // Every catalog-ref kind (dataset, evaluator, trainer, the classical
  // model's parts) - generated from the one list, so a new kind can't be
  // left without a renderer (ReactFlow would draw it as a blank default box).
  ...Object.fromEntries(CATALOG_REF_KINDS.map((kind) => [kind, CatalogRefNode])),
};
