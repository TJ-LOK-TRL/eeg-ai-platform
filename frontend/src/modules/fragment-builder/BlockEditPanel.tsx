import { useState } from 'react';

import type { CatalogParam, WeightOptionsCatalog } from '../../shared/api/fragment';
import { ParamsPanel } from '../../shared/components/ParamsPanel';
import { MergeEditPanel } from './MergeEditPanel';
import type { BlockShape, FragmentBlockSpec } from './types';

interface BlockEditPanelProps {
  block: FragmentBlockSpec;
  shape: BlockShape | null;
  fuseOptions: string[];
  catalogParams?: CatalogParam[];
  // For a layer's init and regularizer (see ParamsEditor).
  weightOptions?: WeightOptionsCatalog;
  contextVariables?: string[];
  onChange: (updated: FragmentBlockSpec) => void;
  onClose: () => void;
}

export function BlockEditPanel(props: BlockEditPanelProps): JSX.Element {
  if (props.block.type === 'Merge') {
    return (
      <MergeEditPanel block={props.block} fuseOptions={props.fuseOptions} onChange={props.onChange} onClose={props.onClose} />
    );
  }
  // key={block.id} forces a fresh mount (and fresh `type` state) whenever
  // the selected block changes - without it, React reuses the same instance
  // across different blocks, so `type`'s useState initializer never reruns
  // and the panel keeps editing under a stale type from whichever block was
  // selected first, silently corrupting the next block's type on any edit.
  return <GenericBlockEditPanel key={props.block.id} {...props} />;
}

function GenericBlockEditPanel({ block, shape, catalogParams, weightOptions, contextVariables, onChange, onClose }: BlockEditPanelProps): JSX.Element {
  const [type, setType] = useState<string>(block.type);

  const extraFields = (
    <>
      {shape && (
        <p className="fragment-builder__message">
          {shape.in.join('x')} -&gt; {shape.out.join('x')}
        </p>
      )}
      <label>
        Type
        <input
          value={type}
          onChange={(event) => {
            setType(event.target.value);
            onChange({ ...block, type: event.target.value, params: block.params });
          }}
        />
      </label>
    </>
  );

  return (
    <ParamsPanel
      resetKey={block.id}
      title="Edit block"
      extraFields={extraFields}
      catalogParams={catalogParams}
      weightOptions={weightOptions}
      contextVariables={contextVariables}
      values={block.params}
      onValuesChange={(next) => onChange({ ...block, type, params: next })}
      onClose={onClose}
    />
  );
}
