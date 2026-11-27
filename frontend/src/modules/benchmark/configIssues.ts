import type { ConfigIssue } from '../../shared/api/runs';
import { parseIssuePath } from '../../shared/configIssues';

export type BenchmarkSection = 'settings' | 'evaluation' | 'datasets' | 'models';

export interface LocatedBenchmarkIssue {
  issue: ConfigIssue;
  section: BenchmarkSection;
  // The dataset/model entry it is about, by position (the config lists them
  // in the page's order, see benchmarkStateToYamlConfig); null for the
  // section as a whole.
  index: number | null;
  // The dataset or evaluator constructor parameter it is about, by name.
  param: string | null;
}

//   datasets[0].dataset.BCICompIV2a.subjects[3]  -> dataset card 0, param 'subjects'
//   datasets[0].preprocessing.trials.epoching    -> dataset card 0
//   models[1].model.NNWrapper...                 -> model card 1
//   evaluation.SessionSplitEvaluator.test_ratio  -> the Evaluation section, param 'test_ratio'
//   name, seeds, parallel, ...                   -> Settings
export function locateBenchmarkIssue(issue: ConfigIssue): LocatedBenchmarkIssue {
  const path = parseIssuePath(issue.path);
  const [section, index, key, , param] = path;
  const entryIndex = typeof index === 'number' ? index : null;
  if (section === 'datasets') {
    return { issue, section: 'datasets', index: entryIndex, param: key === 'dataset' && typeof param === 'string' ? param : null };
  }
  if (section === 'models') return { issue, section: 'models', index: entryIndex, param: null };
  if (section === 'evaluation') {
    const evaluatorParam = path[2];
    return { issue, section: 'evaluation', index: null, param: typeof evaluatorParam === 'string' ? evaluatorParam : null };
  }
  return { issue, section: 'settings', index: null, param: null };
}
