from __future__ import annotations

from typing import Any, Dict, List

from src.data.data_specs import DataSpecs
from src.evaluation.evaluators.hooks import PrintProgressHook
from src.evaluation.results import EvaluationResult
from src.experiments.yaml.loader import ExperimentYamlLoader, validate_experiment_config
from src.models.core.i_model import IModel

from common.training_progress import publish_progress
from workers.experiment.progress import ProgressCallback, SubjectProgressHook
from workers.shared.config import settings

def validate_experiment(yaml_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    The engine's own check of an experiment config: every issue with its
    YAML path, without loading data or using the GPU. Problems in the config
    are in the report; this only raises if the engine itself breaks.
    """
    return validate_experiment_config(yaml_config).to_dict()


def run_experiment(yaml_config: Dict[str, Any], task_id: str) -> Dict[str, Any]:
    """
    Load the combined experiment YAML (dataset/preprocessing/arch/evaluation/
    trainer sections) and actually run it - the one place the site hands off
    to the engine's own Experiment.run(), same as every other worker module
    only wraps the engine's real classes instead of reimplementing them.

    A ProgressCallback is spliced onto every TrainerConfig of the built model's
    training procedure before running, so every subject/fold's Trainer reports
    epoch-by-epoch progress over Redis without any change to the engine itself -
    Experiment.model_factory is a plain, mutable field, and TrainerConfig.callbacks
    accepts direct Callback instances alongside the framework's own built-ins. A
    SubjectProgressHook is spliced in the same way via each
    EvaluationConfig.params['hooks'], for exact (not epoch-approximated)
    subject-level accuracy and the true subject count/ids.
    """
    # Experiment.run() spends its first stretch loading/caching the dataset
    # and running the global preprocessing pipeline, all before the first
    # subject_start hook fires - with no progress event in that window, the
    # popup just says "connecting..." for however long that takes. This
    # gives it something honest to show instead.
    publish_progress(settings.celery_broker_url, task_id, {'type': 'loading'})

    # Validates first and raises with every error (ConfigValidationError).
    experiment = ExperimentYamlLoader.load(yaml_config)
    original_factory = experiment.model_factory

    def wrapped_factory(specs: DataSpecs) -> IModel:
        model = original_factory(specs)
        # An NNWrapper trains by a procedure of one or more runs (SingleRun,
        # RetrainOnValidation, ...): every run reports its own epochs.
        training = getattr(model, 'training', None)
        for train_config in (training.configs() if training is not None else []):
            train_config.callbacks.append(ProgressCallback(task_id=task_id, n_epochs=train_config.n_epochs))
        return model

    experiment.model_factory = wrapped_factory
    for evaluation_config in experiment.evaluations:
        evaluation_config.params['hooks'] = [PrintProgressHook(), SubjectProgressHook(task_id=task_id)]

    try:
        results: List[EvaluationResult] = experiment.run()
    except Exception as exc:
        publish_progress(settings.celery_broker_url, task_id, {'type': 'error', 'message': str(exc)})
        raise

    # compute_all_metrics() is lazy on the framework side (F1/kappa/MCC/
    # confusion matrix, via sklearn) - it just never gets called unless
    # something asks for it. per_subject_results is already populated by
    # every evaluator's run(), so this is free to call here with no other
    # change needed.
    for result in results:
        result.compute_all_metrics()

    publish_progress(settings.celery_broker_url, task_id, {'type': 'done'})
    return {'results': [result.to_dict() for result in results]}
