from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Optional

from src.evaluation.evaluators.hooks import EvaluationHook
from src.evaluation.results import SubjectResult
from src.training.callbacks import Callback

from common.training_progress import publish_progress
from workers.shared.config import settings


class ProgressCallback(Callback):
    """
    Site-side callback that publishes each epoch's metrics over Redis so the
    backend can relay them to a WebSocket-connected browser in real time.

    Not framework logic - TrainerConfig.callbacks accepts plain Callback
    instances directly (no @register_callback/YAML entry needed), so this
    lives entirely in the site and is injected by wrapping the Experiment's
    model_factory in engine.py, never touching the engine itself.
    """

    name: ClassVar[str] = 'site_progress'

    def __init__(self, task_id: str, n_epochs: int, step_box: Optional[List[int]] = None) -> None:
        self.task_id = task_id
        self.n_epochs = n_epochs
        # A multi-subject/fold evaluator clones this callback once per
        # Trainer, and each Trainer.fit() call restarts its own 'epoch' at 0
        # - so 'epoch' alone repeats across subjects and isn't safe as a
        # chart x-axis (subject 2's epoch 1 would overwrite subject 1's).
        # step_box is a one-item list shared by reference across every
        # clone() below, so it keeps counting up across the whole
        # experiment regardless of how many subjects/folds run through it.
        self.step_box: List[int] = step_box if step_box is not None else [0]

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any]) -> bool:
        self.step_box[0] += 1
        publish_progress(settings.celery_broker_url, self.task_id, {
            'type': 'epoch',
            'step': self.step_box[0],
            'epoch': epoch + 1,
            'n_epochs': self.n_epochs,
            'train_loss': logs.get('train_loss'),
            'train_acc': logs.get('train_acc'),
            'val_loss': logs.get('val_loss'),
            'val_acc': logs.get('val_acc'),
        })
        # Never asks training to stop: a cancelled run is stopped by its
        # task's CancelWatch (workers/shared/cancel_watch.py), for every kind.
        return False

    def clone(self) -> 'ProgressCallback':
        # Every subject/fold gets its own Trainer -> its own callback clone,
        # but they all share the same task_id and step_box, so every clone
        # still reports onto the one channel/history list for this training
        # run with a strictly increasing step.
        return ProgressCallback(task_id=self.task_id, n_epochs=self.n_epochs, step_box=self.step_box)

    def to_dict(self) -> Dict[str, Any]:
        # Never constructed from YAML, only direct Python construction below
        # - required by the ABC, but there is nothing meaningful to persist.
        return {}


class SubjectProgressHook(EvaluationHook):
    """
    Site-side hook that publishes exact subject-level progress - the true
    subject id, the total subject count up front, and the real held-out
    accuracy computed by execute_run() (not the last training epoch's
    val_acc, which ProgressCallback above has to use as an approximation
    since it never sees the post-training test-set prediction).

    Injected by engine.py into each EvaluationConfig.params['hooks'] before
    Experiment.run(), same non-invasive pattern as ProgressCallback -
    BaseEvaluator.hooks is a plain mutable dataclass field, no framework
    change needed beyond the hook mechanism itself.
    """

    def __init__(self, task_id: str) -> None:
        self.task_id = task_id

    def on_subject_start(self, subject_id: int, subj_idx: int, n_subjects: int) -> None:
        publish_progress(settings.celery_broker_url, self.task_id, {
            'type': 'subject_start',
            'subject_id': subject_id,
            'subject_index': subj_idx + 1,
            'n_subjects': n_subjects,
        })

    def on_subject_end(self, subject_id: int, result: SubjectResult) -> None:
        publish_progress(settings.celery_broker_url, self.task_id, {
            'type': 'subject_end',
            'subject_id': subject_id,
            'accuracy': result.accuracy,
        })
