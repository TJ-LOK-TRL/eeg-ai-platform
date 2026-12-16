import axios from 'axios';

import { apiClient } from './client';

export interface ExportedFolder {
  blob: Blob;
  // e.g. 'my-experiment.zip', as the server names it.
  filename: string;
}

// The experiment as a zipped folder of plain Python that runs without the
// site: main.py, the engine code it uses, and how to install and run it (see
// backend/modules/exports and workers/export). A config with errors is
// refused like a run (422 with its issues, see configIssuesOf).
export async function exportExperiment(title: string, yamlConfig: Record<string, unknown>): Promise<ExportedFolder> {
  try {
    const response = await apiClient.post<Blob>('/api/exports/experiment', { title, yaml_config: yamlConfig }, { responseType: 'blob' });
    const disposition: string = String(response.headers['content-disposition'] ?? '');
    const match: RegExpExecArray | null = /filename="([^"]+)"/.exec(disposition);
    return { blob: response.data, filename: match?.[1] ?? 'experiment.zip' };
  } catch (err) {
    throw await withJsonErrorBody(err);
  }
}

// A blob request's error body arrives as a Blob too: read back as JSON, so
// apiErrorMessage and configIssuesOf can see its detail and issues.
async function withJsonErrorBody(err: unknown): Promise<unknown> {
  if (axios.isAxiosError(err) && err.response?.data instanceof Blob) {
    try {
      err.response.data = JSON.parse(await err.response.data.text());
    } catch {
      // Not JSON: leave the error as it came.
    }
  }
  return err;
}
