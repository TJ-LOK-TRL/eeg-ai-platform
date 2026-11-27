import type { EvaluationResultData } from '../../shared/api/experiment';
import type { RunConfig } from '../../shared/api/runs';
import { TrainingProgressPopup } from '../experiment/TrainingProgressPopup';
import { RunHistoryPanel } from '../runs/RunHistoryPanel';

interface HistoryPanelProps {
  // Training runs are experiment-tab runs, so "open" means open (or focus)
  // that experiment tab back in the same Builder canvas - the panel itself
  // has no navigation concept of its own.
  onOpenExperiment: (experimentId: number) => void;
  // Opens what a run ran as a new unsaved experiment tab.
  onOpenRunConfig: (run: RunConfig) => void;
  onClose: () => void;
}

export function HistoryPanel({ onOpenExperiment, onOpenRunConfig, onClose }: HistoryPanelProps): JSX.Element {
  return (
    <RunHistoryPanel<EvaluationResultData>
      kind="experiment"
      title="Training history"
      sourceLabel="Experiment"
      emptyMessage="No training runs yet - open an Experiment tab and click Train."
      onOpenSource={onOpenExperiment}
      onOpenRunConfig={onOpenRunConfig}
      openRunConfigTitle="Open what this run ran in a new tab, unsaved (saving it creates a new experiment)"
      onClose={onClose}
      renderProgress={(view) => (
        <TrainingProgressPopup
          key={view.runId}
          runId={view.runId}
          results={view.results}
          resultsError={view.resultsError}
          finishedStatus={view.finishedStatus ?? undefined}
          onClose={view.onClose}
          onCancel={view.onCancel}
        />
      )}
    />
  );
}
