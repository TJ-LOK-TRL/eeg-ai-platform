import type { CatalogParam, WeightOptionsCatalog } from '../../shared/api/fragment';
import { ParamsPanel } from '../../shared/components/ParamsPanel';
import type { FragmentBlockSpec } from './types';

interface ModelOptionsPanelProps {
  // The Start node, which holds the model's options as its params.
  block: FragmentBlockSpec;
  // The options a model takes (arch_options in the block catalog).
  catalogParams?: CatalogParam[];
  weightOptions?: WeightOptionsCatalog;
  contextVariables?: string[];
  onChange: (updated: FragmentBlockSpec) => void;
  onClose: () => void;
}

// What applies to the model as a whole, written next to its blocks - e.g. a
// default weight initialisation for every layer that doesn't set its own.
// Used as a group in a bigger model, they still cover only its own blocks.
export function ModelOptionsPanel({ block, catalogParams, weightOptions, contextVariables, onChange, onClose }: ModelOptionsPanelProps): JSX.Element {
  return (
    <ParamsPanel
      resetKey={block.id}
      title="Model options"
      facts={
        <p className="fragment-builder__message">
          Apply to every block of this model, also wherever it is used as a group - unless a group inside it or a block sets its own.
        </p>
      }
      catalogParams={catalogParams}
      weightOptions={weightOptions}
      contextVariables={contextVariables}
      values={block.params}
      onValuesChange={(next) => onChange({ ...block, params: next })}
      onClose={onClose}
    />
  );
}
