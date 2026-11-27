"""
What a saved dataset's get_data() params did before the engine read recordings (engine
5b85631 .. 2b01392), as recording steps and an epoching window. Frozen with the migrations that
convert saved configs from that format (0005 experiments, 0006 benchmarks).
"""
from typing import Any, Dict, List, Tuple

Json = Dict[str, Any]

MOVED_PARAMS = ('tmin', 'tmax', 'fmin', 'fmax', 'resample', 'channel_types', 'channels')

# get_data()'s old defaults, for the dataset classes saved configs use. The MOABB ones filtered
# 8-32 Hz, kept EEG channels and resampled to 250 Hz unless told otherwise.
MOABB_DEFAULTS: Json = {'fmin': 8.0, 'fmax': 32.0, 'resample': 250.0, 'channel_types': ['eeg'], 'channels': None}
MOABB_CLASSES: Dict[str, Json] = {
    'BCICompIV2a': {'tmin': 0.0, 'tmax': 4.0, 'native_sfreq': 250.0},
    'AlexMotorImagery': {'tmin': 0.0, 'tmax': 3.0, 'native_sfreq': 512.0},
    'Zhou2016MI': {'tmin': 0.0, 'tmax': 5.0, 'native_sfreq': 250.0},
}
# InnerSpeech's window was relative to the cue (default 0.5-4.0 s before engine d53870a); the
# recordings' marker is at the action onset, 0.5 s later.
INNER_SPEECH_DEFAULTS: Json = {'tmin': 0.5, 'tmax': 4.0}
INNER_SPEECH_SHIFT = -0.5
# Datasets without a window or filter of their own: cut with the epoching's defaults.
PLAIN_CLASSES = frozenset({'DummySyntheticDataset'})


def window_and_recordings(class_name: str, params: Json) -> Tuple[Json, List[Tuple[str, Json]]]:
    """The EventEpoching params and the recording steps that do what the dataset's get_data() params did."""
    if class_name in MOABB_CLASSES:
        info = {**MOABB_DEFAULTS, **MOABB_CLASSES[class_name], **{k: v for k, v in params.items() if v is not None}}
        steps: List[Tuple[str, Json]] = [
            ('SelectChannels', {'channels': list(info['channels'])} if info.get('channels') else {'types': list(info['channel_types'])}),
            ('ToMicrovolts', {}),
            ('BandpassFilter', {'sfreq': float(info['native_sfreq']), 'l_freq': float(info['fmin']), 'h_freq': float(info['fmax'])}),
        ]
        if float(info['resample']) != float(info['native_sfreq']):
            steps.append(('Resample', {'sfreq_in': float(info['native_sfreq']), 'sfreq_out': float(info['resample'])}))
        return {'tmin': info['tmin'], 'tmax': info['tmax']}, steps
    if class_name == 'InnerSpeech':
        info = {**INNER_SPEECH_DEFAULTS, **{k: v for k, v in params.items() if v is not None}}
        return {'tmin': round(float(info['tmin']) + INNER_SPEECH_SHIFT, 6), 'tmax': round(float(info['tmax']) + INNER_SPEECH_SHIFT, 6)}, []
    if class_name in PLAIN_CLASSES:
        return {}, []
    raise NotImplementedError(f'The migrations do not know how {class_name}.get_data() used its window and filter params.')
