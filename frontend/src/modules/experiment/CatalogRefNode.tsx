import type { NodeProps } from 'reactflow';

import { SourceHandles, TargetHandles } from '../../shared/flowHandles';
import { isClassicalKind, type CatalogRefNodeData } from './types';

export function CatalogRefNode({ data, selected }: NodeProps<CatalogRefNodeData>): JSX.Element {
  const { kind, ref, onDelete } = data;
  const classNames = ['block-node', `block-node--${kind}`];
  if (selected) classNames.push('block-node--selected');

  return (
    <div className={classNames.join(' ')}>
      <button
        type="button"
        className="block-node__delete"
        onClick={(event) => {
          event.stopPropagation();
          onDelete(ref.id);
        }}
        title="Delete block"
      >
        x
      </button>
      <span className="block-node__label">{ref.displayName}</span>
      {/* A dataset feeds *into* the pipeline (source) but also needs a
          target - that's the handle Start connects to, since only what's
          reachable from Start counts as active. An evaluator is the sink at
          the far end, so target-only is enough for that role. A trainer
          isn't part of the data flow either way (it's detected by node
          type, not connectivity, same as the others) - but it still gets
          both so it can be wired next to whatever it configures instead of
          floating unconnected on the canvas. An epoching step sits between
          the dataset and the rest, like a dataset. */}
      {(kind === 'dataset' || kind === 'epoching') && (
        <>
          <TargetHandles />
          <SourceHandles />
        </>
      )}
      {kind === 'evaluator' && <TargetHandles />}
      {/* A classical model's parts are its data flow, wired in order - see
          isAllowedClassicalInput. */}
      {isClassicalKind(kind) && (
        <>
          <TargetHandles />
          <SourceHandles />
        </>
      )}
      {kind === 'trainer' && (
        <>
          <TargetHandles />
          <SourceHandles />
        </>
      )}
    </div>
  );
}
