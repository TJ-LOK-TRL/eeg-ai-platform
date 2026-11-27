import type { BenchmarkCombinationResult } from '../../shared/api/benchmark';
import type { RunConfig } from '../../shared/api/runs';
import { RunHistoryPanel } from '../runs/RunHistoryPanel';
import { BenchmarkProgressPopup } from './BenchmarkProgressPopup';

interface BenchmarkHistoryPanelProps {
  onOpenBenchmark: (benchmarkId: number) => void;
  // Opens what a run ran as a new, unsaved benchmark.
  onOpenRunConfig: (run: RunConfig) => void;
  onClose: () => void;
}

export function BenchmarkHistoryPanel({ onOpenBenchmark, onOpenRunConfig, onClose }: BenchmarkHistoryPanelProps): JSX.Element {
  return (
    <RunHistoryPanel<BenchmarkCombinationResult>
      kind="benchmark"
      title="Benchmark history"
      sourceLabel="Benchmark"
      emptyMessage="No benchmark runs yet - click Run to start one."
      onOpenSource={onOpenBenchmark}
      onOpenRunConfig={onOpenRunConfig}
      openRunConfigTitle="Open what this run ran as a new benchmark, unsaved (saving it creates a new benchmark)"
      onClose={onClose}
      renderProgress={(view) => (
        <BenchmarkProgressPopup
          key={view.runId}
          runId={view.runId}
          finishedStatus={view.finishedStatus ?? undefined}
          results={view.results}
          resultsError={view.resultsError}
          onClose={view.onClose}
          onCancel={view.onCancel}
        />
      )}
    />
  );
}
