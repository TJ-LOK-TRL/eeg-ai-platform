"""
Repetitions of a model folder's config, shared by run_engine.py and the site's
motor_imagery_experiments.py so that the engine and the site run the same spec:

    seed:  the run's global seed (the spec's top-level `seed`), which draws the initial
           weights; EEG-SimpleConv's authors average 5 initialisations per subject. Where
           the validation trials are drawn at random (RandomHoldout: SCCNet's, which stands
           in for its authors' scattered trials), the seed also draws them, as the
           evaluator's random_state (the engine's default is 42, so seed 42 keeps its
           draw); a validation set fixed by the authors' scheme stays as it is.
    block: the contiguous block of the training session that validates
           (BlockHoldout); EEGNet's author rotates the three thirds of session T.

Each repetition's result files carry its suffix (e.g. engine_config_seed43.json).
"""
from __future__ import annotations

import copy
from typing import Any, Dict, Optional, Tuple

Json = Dict[str, Any]
ENGINE_VALIDATION_RATIO: float = 0.2   # the engine's evaluators' default validation_ratio


def draws_validation(params: Json) -> bool:
    """Whether an evaluator draws its validation trials at random: a RandomHoldout, the engine's
    default validation_split, with a validation_ratio above 0."""
    split: Json = params.get('validation_split') or {'RandomHoldout': {}}
    return float(params.get('validation_ratio', ENGINE_VALIDATION_RATIO)) > 0 and list(split) == ['RandomHoldout']


def repetition(config: Json, seed: Optional[int] = None, block: Optional[int] = None) -> Tuple[Json, str, str]:
    """(the config with the repetition applied, its file suffix, its run-name label)."""
    config = copy.deepcopy(config)
    (evaluator, params), = config['evaluation'].items()
    suffix, labels = '', []
    if seed is not None:
        config['seed'] = seed
        suffix += f'_seed{seed}'
        labels.append(f'seed {seed}')
    if block is not None:
        params['validation_split'] = {'BlockHoldout': {'block': block}}
        suffix += f'_block{block}'
        labels.append(f'validation block {block}')
    if seed is not None and draws_validation(params):
        params['random_state'] = seed
    return config, suffix, ', '.join(labels)
