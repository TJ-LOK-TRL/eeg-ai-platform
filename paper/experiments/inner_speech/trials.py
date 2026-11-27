"""
The inner-speech trials every script here reads, as a site experiment reads them: the
engine's TrialPipeline over InnerSpeech's recordings, each trial cut by EventEpoching
around its marker at the action onset, 0.5 s after the cue, the window's end excluded
(512 samples for 2 s at 256 Hz). Windows are given here as the papers give them, in
seconds after the cue; epoching() is the site's Epoching node for the same window.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from src.data.data_specs import DataSpecs
from src.data.trial_set import TrialSet
from src.datasets.imagined_speech.inner_speech import InnerSpeech
from src.preprocessing.epoching import EventEpoching
from src.preprocessing.pipelines import TrialPipeline

ACTION_ONSET: float = 0.5  # each trial's marker, in seconds after the cue

Json = Dict[str, Any]


def epoching(start: float, stop: float) -> Json:
    """The EventEpoching spec of the window start-stop seconds after the cue."""
    return {'EventEpoching': {'tmin': start - ACTION_ONSET, 'tmax': stop - ACTION_ONSET}}


def subject_trial_set(subject: int, start: float, stop: float, **dataset_params: Any) -> Tuple[TrialSet, DataSpecs]:
    """The trials of InnerSpeech(subjects=[subject], **dataset_params), start-stop seconds after the
    cue, with each one's session, and their specs."""
    dataset = InnerSpeech(subjects=[subject], **dataset_params)
    pipeline = TrialPipeline(epoching=EventEpoching(**epoching(start, stop)['EventEpoching']))
    return pipeline.load(dataset), pipeline.specs(dataset)


def subject_trials(subject: int, start: float, stop: float, **dataset_params: Any) -> Tuple[np.ndarray, np.ndarray, DataSpecs]:
    """(X, y, specs) of InnerSpeech(subjects=[subject], **dataset_params), its trials start-stop
    seconds after the cue."""
    trials, specs = subject_trial_set(subject, start, stop, **dataset_params)
    return trials.X, trials.y, specs
