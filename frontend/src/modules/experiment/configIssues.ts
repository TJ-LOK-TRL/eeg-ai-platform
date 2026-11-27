import type { ConfigIssue } from '../../shared/api/runs';
import { parseIssuePath } from '../../shared/configIssues';
import type { SpecPath, SpecSource } from '../../shared/specYaml';

export interface LocatedExperimentIssue {
  issue: ConfigIssue;
  // The node the issue is about, when it can be pinned to one.
  nodeId: string | null;
  // The constructor/trainer parameter it is about, by name.
  param: string | null;
}

function startsWith(path: SpecPath, prefix: SpecPath): boolean {
  return prefix.length <= path.length && prefix.every((segment, index) => path[index] === segment);
}

// Pins an engine issue to the node (and parameter) it came from, through the
// sources the compile recorded (see compileExperimentGraph): the deepest
// part of the config containing the issue's path is its node; the param is
// the source's own (a grid key's), or the segment right below the node's
// params mapping:
//   dataset.BCICompIV2a.subjects[1]                           -> dataset node, 'subjects'
//   preprocessing.trials.epoching.EventEpoching.tmin          -> epoching node, 'tmin'
//   model.NNWrapper.training.SingleRun.config.TrainerConfig.lr -> trainer node, 'lr'
//   model.NNWrapper.training.RetrainOnValidation.max_epochs   -> trainer node, 'max_epochs'
//   model.NNWrapper.nn_model.FragmentModel.blocks[2]...       -> that block (or its group) node
//   model.EncoderClassifierWrapper...PipelineClassifier.cv    -> classifier node, 'cv'
//   ...PipelineClassifier.param_grid.kbestselector__k         -> that step node, 'k'
export function locateExperimentIssue(issue: ConfigIssue, sources: SpecSource[]): LocatedExperimentIssue {
  const path = parseIssuePath(issue.path);
  let best: SpecSource | null = null;
  for (const source of sources) {
    if (startsWith(path, source.path) && (best === null || source.path.length > best.path.length)) best = source;
  }
  if (best === null) return { issue, nodeId: null, param: null };
  const below = best.paramsPath && startsWith(path, best.paramsPath) ? path[best.paramsPath.length] : undefined;
  return { issue, nodeId: best.nodeId, param: best.param ?? (typeof below === 'string' ? below : null) };
}
