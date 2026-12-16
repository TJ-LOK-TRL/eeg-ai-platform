"""
The main.py of an exported experiment: the experiment the engine's
ExperimentYamlLoader builds from a config, written as plain Python against the
engine's own classes, the way Experiment's docstring shows it built by hand.

Each section of the config becomes the code its loader runs:

    dataset        the dataset class, with the entry's parameters
    preprocessing  PreprocessingConfig(trials=TrialPipeline(...), split=SplitPipeline([...])),
                   as PreprocessingYamlLoader.from_plan assembles it
    evaluation     EvaluationConfig(cls=..., params={...}), each param already built
                   (EvaluationConfig.build passes a built object through unchanged)
    model          build_model(specs), what ModelYamlLoader.factory builds for the
                   post-preprocessing DataSpecs; '$n_classes' is specs.n_classes, etc.
    seed           Experiment(seed=...)

Every evaluation also gets PrintProgressHook, so a run in a terminal shows which
subject it is on, as a run on the site does.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Tuple

from src.data.data_specs import DataSpecs
from src.evaluation.evaluators.hooks import PrintProgressHook
from src.evaluation.yaml.loader import EvaluationConfig
from src.experiments.experiment import Experiment
from src.experiments.yaml.loader import ExperimentPlan, ExperimentYamlLoader
from src.experiments.yaml.model_loader import MODEL_CONTEXT_KEYS
from src.models.core.i_model import IModel
from src.preprocessing.per_subject_pipeline import SplitPipeline
from src.preprocessing.pipelines import PreprocessingPipeline, RecordingPipeline, TrialPipeline
from src.preprocessing.yaml.loader import PreprocessingConfig, PreprocessingPlan
from src.registry.object_checker import IssueCollector, ValidationReport, join_path
from workers.export.source import INDENT, Code, Imports, SpecError, SpecSource, call, object_source, plain, sequence

PROJECT: str = 'src'
LIB_DIR: str = 'lib'

# Names main.py defines itself; an imported class never takes one.
RESERVED: Tuple[str, ...] = ('sys', 'Path', 'SEED', 'build_experiment', 'build_model', 'specs', 'dataset',
                             'preprocessing', 'evaluations', 'result')


@dataclass(frozen=True)
class ExperimentScript:
    """main.py's source, or why the config cannot be exported (its validation errors)."""
    source: Optional[str]
    report: ValidationReport


def experiment_script(config: Dict[str, Any], title: str) -> ExperimentScript:
    """
    main.py for an experiment config. No source when the engine finds errors in the config, or
    when a part the engine only builds once the run starts would fail (e.g. an evaluator's
    validation_split naming a class that does not exist): that is reported as an error too.
    """
    issues = IssueCollector()
    plan = ExperimentYamlLoader.interpret(config, issues)
    if not issues.report().ok:
        return ExperimentScript(source=None, report=issues.report())
    try:
        source = _ScriptWriter(plan, config).write(title)
    except SpecError as e:
        issues.error(e.path, e.code, f'This cannot be written as Python, and the run would fail here too: {e.message}')
        return ExperimentScript(source=None, report=issues.report())
    return ExperimentScript(source=source, report=issues.report())


class _ScriptWriter:

    def __init__(self, plan: ExperimentPlan, config: Dict[str, Any]) -> None:
        self._plan: ExperimentPlan = plan
        self._config: Dict[str, Any] = config
        self._imports: Imports = Imports(set(RESERVED))
        self._steps: SpecSource = SpecSource(self._imports)
        model_variables = {key: 'specs' if key == 'specs' else f'specs.{key}' for key in MODEL_CONTEXT_KEYS}
        self._model: SpecSource = SpecSource(self._imports, model_variables)

    def write(self, title: str) -> str:
        plan = self._plan
        assert plan.dataset is not None and plan.preprocessing is not None and plan.model is not None
        experiment = self._name(Experiment)
        data_specs = self._name(DataSpecs)
        model_type = self._name(IModel)

        dataset       = self._dataset(plan)
        preprocessing = self._preprocessing(plan.preprocessing)
        evaluations   = sequence([self._evaluation(config, path) for config, path in zip(plan.evaluations, self._evaluation_paths())])
        model         = self._model.write(plan.model.spec, 'model')

        body = [
            f'def build_experiment() -> {experiment}:',
            '    # The dataset whose recordings are read (its constructor reads no data).',
            '    dataset = ' + dataset.render(INDENT, INDENT + len('dataset = ')),
            '',
            '    # How the trials are cut from the recordings, and the steps run on each train/test split.',
            '    preprocessing = ' + preprocessing.render(INDENT, INDENT + len('preprocessing = ')),
            '',
            '    # How the model is trained and tested.',
            '    evaluations = ' + evaluations.render(INDENT, INDENT + len('evaluations = ')),
            '',
            f'    return {experiment}(',
            '        dataset=dataset,',
            '        model_factory=build_model,',
            '        evaluations=evaluations,',
            '        preprocessing=preprocessing,',
            '        seed=SEED,',
            '    )',
            '',
            '',
            f'def build_model(specs: {data_specs}) -> {model_type}:',
            '    """A new model for the trials the preprocessing makes: specs gives their n_channels, n_times,',
            '    n_classes and sfreq."""',
            '    return ' + model.render(INDENT, INDENT + len('return ')),
            '',
            '',
            "if __name__ == '__main__':",
            '    for result in build_experiment().run():',
            '        print(result)',
        ]
        others, project = self._imports.lines(PROJECT)
        head = [
            '"""',
            title.replace('\\', '/').replace('"""', "'''"),     # inside a docstring
            '',
            'Written by the EEG platform from this experiment\'s configuration (experiment.yaml, next to',
            'this file). The engine code it uses is in lib/. README.md says how to install and run it:',
            '',
            '    python main.py',
            '"""',
            'import sys',
            'from pathlib import Path',
            '',
            *others,
            *([''] if others else []),
            '# The engine code this experiment uses.',
            f"sys.path.insert(0, str(Path(__file__).resolve().parent / '{LIB_DIR}'))",
            '',
            *project,
            '',
            f'SEED = {plan.seed}',
            '',
            '',
        ]
        return '\n'.join(head + body) + '\n'

    def _name(self, obj: Any) -> str:
        return object_source(obj, self._imports)

    def _dataset(self, plan: ExperimentPlan) -> Code:
        """The class the loader instantiated, with the entry's parameters as written: it calls klass(**args)."""
        assert plan.dataset is not None and plan.dataset.dataset is not None
        _, args = next(iter(plan.dataset.entry.items()))
        return call(self._name(type(plan.dataset.dataset)), [(str(key), plain(value)) for key, value in (args or {}).items()])

    def _preprocessing(self, plan: PreprocessingPlan) -> Code:
        """PreprocessingConfig as PreprocessingYamlLoader.from_plan assembles it; empty stages left out."""
        trials: List[Tuple[str, Code]] = []
        trials_path = 'preprocessing.trials'
        if plan.recording_specs:
            trials.append(('on_recordings', self._pipeline(RecordingPipeline, plan.recording_specs,
                                                           join_path(trials_path, 'on_recordings'))))
        trials.append(('epoching', self._steps.write(plan.epoching_spec, join_path(trials_path, 'epoching'))))
        if plan.trial_specs:
            trials.append(('on_trials', self._pipeline(PreprocessingPipeline, plan.trial_specs,
                                                       join_path(trials_path, 'on_trials'))))
        args: List[Tuple[str, Code]] = [('trials', call(self._name(TrialPipeline), trials))]
        if plan.split_specs:
            preprocessing = self._config.get('preprocessing') or {}
            split_key = 'split' if preprocessing.get('split') or not preprocessing.get('per_subject') else 'per_subject'
            args.append(('split', self._pipeline(SplitPipeline, plan.split_specs, join_path('preprocessing', split_key))))
        return call(self._name(PreprocessingConfig), args)

    def _pipeline(self, pipeline: type, specs: List[Any], path: str) -> Code:
        """pipeline([step, ...]): from_plan passes the built steps as the one positional argument."""
        steps = sequence([self._steps.write(spec, join_path(path, i)) for i, spec in enumerate(specs)])
        return Code(f'{self._name(pipeline)}([', steps.parts, '])')

    def _evaluation_paths(self) -> List[str]:
        """Where each evaluation is in the YAML: 'evaluation.Class' or, in a list, 'evaluation[i].Class'."""
        section = self._config.get('evaluation')
        entries = list(enumerate(section)) if isinstance(section, list) else [(None, section)]
        return [join_path('evaluation' if i is None else join_path('evaluation', i), str(next(iter(entry))))
                for i, entry in entries if isinstance(entry, dict) and len(entry) == 1]

    def _evaluation(self, config: EvaluationConfig, path: str) -> Code:
        params: List[Tuple[Any, Code]] = [(key, self._steps.write(value, join_path(path, str(key))))
                                          for key, value in config.params.items()]
        if 'hooks' not in config.params and 'hooks' in {f.name for f in fields(config.cls)}:
            params.append(('hooks', sequence([call(self._name(PrintProgressHook), [])])))
        params_code = Code('{', tuple((f'{key!r}: ', value) for key, value in params), '}')
        return call(self._name(EvaluationConfig), [('cls', Code(self._name(config.cls))), ('params', params_code)])

