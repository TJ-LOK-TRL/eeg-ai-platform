import { useState } from 'react';

import { apiErrorMessage } from '../../shared/api/client';
import { exportExperiment } from '../../shared/api/exports';
import { saveFile } from '../../shared/saveFile';
import { compileExperimentGraph } from '../experiment/yamlSync';
import type { BuilderTab } from './tabs';

export interface ExportState {
  // The tab being exported, or whose export failed - the toolbar shows the
  // state on that tab only.
  tabId: string;
  status: 'exporting' | 'error';
  // Why it failed: the first line, and all of it for a tooltip.
  message: string;
  details: string;
}

export interface ExperimentExport {
  exportState: ExportState | null;
  handleExport: (tab: BuilderTab) => Promise<void>;
}

// "Export Python": the experiment tab's graph compiled as for a run, sent to
// be written as plain Python, and the zipped folder handed to the browser.
export function useExperimentExport(): ExperimentExport {
  const [exportState, setExportState] = useState<ExportState | null>(null);

  async function handleExport(tab: BuilderTab): Promise<void> {
    if (tab.kind !== 'experiment' || exportState?.status === 'exporting') return;
    setExportState({ tabId: tab.id, status: 'exporting', message: '', details: '' });
    const fail = (details: string): void => {
      setExportState({ tabId: tab.id, status: 'error', message: details.split('\n')[0], details });
    };

    try {
      const { yamlConfig, error: compileError } = await compileExperimentGraph(tab.nodes, tab.edges);
      if (compileError) {
        fail(compileError);
        return;
      }
      const folder = await exportExperiment(tab.name, yamlConfig);
      saveFile(folder.blob, folder.filename);
      setExportState(null);
    } catch (err) {
      fail(apiErrorMessage(err, 'The export failed.'));
    }
  }

  return { exportState, handleExport };
}
