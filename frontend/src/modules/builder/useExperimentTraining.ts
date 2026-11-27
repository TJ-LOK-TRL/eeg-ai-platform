import { useEffect, useRef, useState } from 'react';

import { apiErrorMessage } from '../../shared/api/client';
import type { EvaluationResultData } from '../../shared/api/experiment';
import { cancelRun, startRun, waitForRun } from '../../shared/api/runs';
import { serializeExperimentEdges, serializeExperimentNodes } from '../experiment/graph';
import { compileExperimentGraph } from '../experiment/yamlSync';
import type { BuilderTab } from './tabs';

// 'starting': the graph is compiling and the run being created - there is no
// run to follow yet, and the Train button must not start a second one.
export type TrainStatus = 'idle' | 'starting' | 'running' | 'done' | 'error' | 'cancelled';

export interface ExperimentTraining {
  trainStatus: TrainStatus;
  trainError: string;
  trainResults: EvaluationResultData[] | null;
  activeRunId: number | null;
  showProgressPopup: boolean;
  setShowProgressPopup: (show: boolean) => void;
  // Train button: ignored while a run is starting, re-opens the progress
  // popup while one is in flight, otherwise starts a new run for `tab` (a
  // no-op unless it's an experiment).
  handleTrainButtonClick: (tab: BuilderTab) => void;
  handleCancelTrain: () => Promise<void>;
}

// One training run at a time, tracked page-wide (not per tab): its status,
// results, the run the progress popup follows, and the wait for it to end.
export function useExperimentTraining(): ExperimentTraining {
  const [trainStatus, setTrainStatus] = useState<TrainStatus>('idle');
  const [trainError, setTrainError] = useState<string>('');
  const [trainResults, setTrainResults] = useState<EvaluationResultData[] | null>(null);
  const [activeRunId, setActiveRunId] = useState<number | null>(null);
  const [showProgressPopup, setShowProgressPopup] = useState<boolean>(false);
  const waitAbortRef = useRef<AbortController | null>(null);

  // Stop waiting on a run if the page is left - the run itself keeps going
  // server-side (and stays visible in History), so coming back and clicking
  // Train again just starts following a new run.
  useEffect(() => {
    return () => {
      waitAbortRef.current?.abort();
    };
  }, []);

  async function handleTrain(tab: BuilderTab): Promise<void> {
    if (tab.kind !== 'experiment') return;
    waitAbortRef.current?.abort();
    setTrainStatus('starting');
    setTrainError('');
    setTrainResults(null);
    setActiveRunId(null);

    const { yamlConfig, error: compileError } = await compileExperimentGraph(tab.nodes, tab.edges);
    if (compileError) {
      setTrainStatus('error');
      setTrainError(compileError);
      return;
    }

    const controller = new AbortController();
    waitAbortRef.current = controller;
    try {
      const { run_id } = await startRun({
        kind: 'experiment',
        name: tab.name,
        yaml_config: yamlConfig,
        experiment_id: tab.savedModelId,
        // Kept with the run, so what it ran can be opened again after the experiment changes.
        graph: { nodes: serializeExperimentNodes(tab.nodes), edges: serializeExperimentEdges(tab.edges) },
      });
      setActiveRunId(run_id);
      setTrainStatus('running');
      setShowProgressPopup(true);
      const run = await waitForRun<EvaluationResultData>(run_id, { signal: controller.signal });
      if (controller.signal.aborted) return;
      if (run.status === 'done') {
        setTrainResults(run.results);
        setTrainStatus('done');
      } else if (run.status === 'cancelled') {
        setTrainStatus('cancelled');
      } else {
        setTrainStatus('error');
        setTrainError(run.error_message ?? 'Training failed');
      }
    } catch (err) {
      if (controller.signal.aborted) return;
      setTrainStatus('error');
      setTrainError(apiErrorMessage(err, 'Training failed'));
    }
  }

  function handleTrainButtonClick(tab: BuilderTab): void {
    if (trainStatus === 'starting') return;
    if (trainStatus === 'running') {
      setShowProgressPopup(true);
      return;
    }
    void handleTrain(tab);
  }

  async function handleCancelTrain(): Promise<void> {
    if (activeRunId === null) return;
    waitAbortRef.current?.abort();
    setTrainStatus('cancelled');
    try {
      await cancelRun(activeRunId);
    } catch {
      // The popup's own WebSocket already reflects the cancel request
      // locally regardless of whether this REST call itself succeeds.
    }
  }

  return {
    trainStatus,
    trainError,
    trainResults,
    activeRunId,
    showProgressPopup,
    setShowProgressPopup,
    handleTrainButtonClick,
    handleCancelTrain,
  };
}
