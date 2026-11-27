import { useMemo } from 'react';

import type { TrainerCatalog } from '../../shared/api/trainer';
import { ClassInstanceListEditor, type ClassInstanceEntry } from '../../shared/components/ClassInstanceListEditor';
import { Dropdown } from '../../shared/components/Dropdown';
import { ParamsEditor } from '../../shared/components/ParamsEditor';
import { asClassSpec } from '../../shared/specYaml';
import type { CatalogRefSpec } from './types';

type TrainingOptions = Pick<CatalogRefSpec, 'procedure' | 'testTime'>;

interface TrainingSettingsProps {
  procedure: CatalogRefSpec['procedure'];
  testTime: CatalogRefSpec['testTime'];
  catalog: TrainerCatalog;
  onChange: (next: TrainingOptions) => void;
}

// The procedure a Trainer node trains by when it names none (see yamlSync.ts).
const DEFAULT_PROCEDURE = 'SingleRun';

// How the network is trained around this node's TrainerConfig - the NNWrapper's
// training procedure (one run, or RetrainOnValidation's two: the validation
// trials choose the model, then join the training trials) - and how the
// trained network adapts to the test trials (NNWrapper.test_time). Both are
// written into the NNWrapper as they are.
export function TrainingSettings({ procedure, testTime, catalog, onChange }: TrainingSettingsProps): JSX.Element {
  const className = procedure?.className ?? DEFAULT_PROCEDURE;
  const entry = catalog.procedures.find((candidate) => candidate.type === className);
  const params = procedure?.params ?? {};

  // The list editor keys its rows by id; test_time is a plain list of {Class: params}.
  const adaptations: ClassInstanceEntry[] = useMemo(
    () =>
      (testTime ?? []).map((spec, index) => {
        const [adaptation, adaptationParams] = asClassSpec(spec) ?? ['', {}];
        return { id: `test-time-${index}`, className: adaptation, params: adaptationParams };
      }),
    [testTime],
  );

  function setProcedure(next: { className: string; params: Record<string, unknown> }): void {
    onChange({ procedure: next.className === DEFAULT_PROCEDURE && Object.keys(next.params).length === 0 ? undefined : next, testTime });
  }

  return (
    <div className="search-settings">
      <strong className="search-settings__title">Training procedure</strong>
      <label>
        Procedure
        <Dropdown
          value={className}
          options={catalog.procedures.map((candidate) => ({ value: candidate.type, label: candidate.label }))}
          onChange={(next) => setProcedure({ className: next, params: {} })}
        />
      </label>
      {entry?.needs_validation && (
        <p className="fragment-builder__message--muted">
          Needs validation trials: give the evaluator a validation split. They choose the model, then join the training trials.
        </p>
      )}
      {entry && entry.params.length > 0 && (
        <ParamsEditor params={entry.params} values={params} onChange={(next) => setProcedure({ className, params: next })} />
      )}

      <strong className="search-settings__title">Test-time adaptation</strong>
      <p className="fragment-builder__message--muted">
        Adapts the trained network to the test trials before predicting them (transductive: a trial's prediction then depends on the
        others predicted with it).
      </p>
      <ClassInstanceListEditor
        catalog={catalog.test_time}
        value={adaptations}
        onChange={(next) =>
          onChange({ procedure, testTime: next.length > 0 ? next.map((row) => ({ [row.className]: row.params })) : undefined })
        }
        addLabel="+ Add adaptation..."
        emptyMessage="None: the trained network predicts the test trials as it is."
      />
    </div>
  );
}
