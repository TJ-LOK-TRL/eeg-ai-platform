from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import numpy as np
import redis

from src.analysis.connectivity import channel_correlation
from src.analysis.entropy import spectral_entropy
from src.analysis.erds import erds_per_class
from src.analysis.psd import BANDS, band_power, compute_psd, relative_band_power
from src.analysis.quality import check_quality
from src.analysis.spatial import channel_power_map
from src.analysis.topomap import channel_layout
from src.datasets.core.base_dataset import BaseDataset
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from workers.shared.config import settings

# EEG spectra above ~45 Hz are dominated by muscle/electrical noise rather
# than brain signal - BANDS itself (src/analysis/psd.py) tops out at 45 Hz,
# so clipping the plotted spectrum there keeps the chart focused on the part
# of it that's actually informative.
PSD_FMAX_HZ = 45.0

# spectral_coherence and phase_locking_value (src/analysis/connectivity.py)
# were tried here too - both loop scipy.signal.coherence/hilbert over every
# channel pair per trial, which measured 30-140s for a single 22-channel
# subject (see PR discussion). channel_correlation is the one connectivity
# measure here that's O(n_channels) instead of O(n_channels^2 * n_trials)
# and stays fast even on the catalog's 60-channel datasets.

# Bumped whenever dataset_analysis's response shape or semantics change -
# folded into the cache key so a code deploy can't serve an old-shaped
# cached response to a frontend that expects the new fields.
_CACHE_VERSION = 5
_CACHE_TTL_SECONDS = 60 * 60 * 24 * 30  # 30 days - MOABB dataset content is static, this is just hygiene

# Same 8-30 Hz range used for the spatial power map and lateralization -
# the typical motor-imagery alpha/beta range, so the topomap animation reads
# as the spatial counterpart to the ERD/ERS story rather than an unrelated
# third band choice.
TOPOMAP_BAND = (8.0, 30.0)
# The frontend interpolates *between* these discrete frames and repaints via
# requestAnimationFrame, so this only controls how finely the underlying
# signal is sampled over time, not how smooth playback looks (that's a pure
# client-side concern) - 20 stays well under a second to compute (measured
# ~0.4s for a 22-channel subject) while giving noticeably finer interpolation
# input than a coarser count would.
TOPOMAP_FRAMES = 20


def _cache_key(name: str, subjects: Optional[List[int]]) -> str:
    # The default (subjects=None) case gets its own fixed slot, separate
    # from any explicit subject list - switching back to "no explicit
    # selection" always resolves that same fast default slot regardless of
    # whatever other subject combinations have been explored meanwhile.
    subjects_key = 'default' if subjects is None else ','.join(str(s) for s in sorted(subjects))
    return f'dataset-analysis-cache:v{_CACHE_VERSION}:{name}:{subjects_key}'


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _to_jsonable(value.tolist())
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return value


def _load_dataset(cls: type, subjects: List[int]) -> BaseDataset:
    """
    Construct `cls` for exactly these subjects. tmin=None/tmax=None is this
    framework's own convention (every motor-imagery dataset's docstring:
    "Pass tmin=None, tmax=None for full trial") for "give me whatever
    pre-cue baseline this dataset captures" - every class's own *default*
    tmin/tmax already trims down to just the post-cue window, which would
    leave no baseline for ERDS below. Falls back to the plain default
    window for dataset kinds that don't expose tmin/tmax at all (e.g.
    imagined-speech).
    """
    try:
        return cls(subjects=subjects, tmin=None, tmax=None)
    except TypeError:
        return cls(subjects=subjects)


def _channel_layout_for(dataset: BaseDataset, subject: int) -> Optional[tuple]:
    """
    (kept_names, kept_indices, kept_pos) aligning src/analysis/topomap.py's
    channel_layout() - which does the actual montage math - onto `dataset`'s
    own channel axis (the one X's channel dimension is indexed by).

    channel_layout() does its own mne.pick_types(eeg=True, exclude='bads')
    scan, which isn't guaranteed to produce the same channel set/order as
    dataset.channel_names (e.g. a dataset configured with extra channel
    types, or a bad-channel exclusion that differs) - matched by name here
    rather than assumed to line up positionally.

    None if this dataset can't produce a layout at all (get_raw() not
    supported the same way, or MNE has no montage for its channels) - rare,
    but callers should degrade gracefully rather than propagate the error.
    """
    try:
        raw = dataset.get_raw([subject])
        layout = channel_layout(raw)
    except Exception:
        return None

    name_to_idx = {name: i for i, name in enumerate(dataset.channel_names)}
    kept = [(name, name_to_idx[name]) for name in layout.ch_names if name in name_to_idx]
    if len(kept) == 0:
        return None
    kept_names = [name for name, _ in kept]
    kept_indices = [idx for _, idx in kept]
    kept_pos = layout.pos[[layout.ch_names.index(name) for name in kept_names]]
    return kept_names, kept_indices, kept_pos


def _topomap_frames(
    dataset: BaseDataset,
    X: np.ndarray,
    y: np.ndarray,
    labels: List[str],
) -> Optional[Dict[str, Any]]:
    """
    Animated scalp topography: band power in TOPOMAP_BAND over TOPOMAP_FRAMES
    consecutive windows tiling [dataset.tmin, dataset.tmax], averaged across
    trials per window - the spatial sibling to the ERD/ERS story above,
    "watch alpha/beta shift across the scalp from baseline to task."
    Per class, plus one 'combined' series averaged across every trial
    regardless of class (the equivalent of MNE's own grand-average evoked
    topomap) - both computed by the same _frames_for sliding-window loop,
    calling the existing band_power() for every window exactly like every
    other per-class breakdown above.
    """
    layout = _channel_layout_for(dataset, dataset.subjects[0])
    if layout is None:
        return None
    kept_names, kept_indices, kept_pos = layout

    tmin, tmax = float(dataset.tmin), float(dataset.tmax)
    window = (tmax - tmin) / TOPOMAP_FRAMES
    t_starts = tmin + np.arange(TOPOMAP_FRAMES) * window
    t_ends = t_starts + window
    sfreq = dataset.sfreq

    def _frames_for(X_subset: np.ndarray) -> np.ndarray:
        frames = []
        for s, e in zip(t_starts, t_ends):
            s_idx = int(round((s - tmin) * sfreq))
            e_idx = int(round((e - tmin) * sfreq))
            frame_power = band_power(X_subset[:, :, s_idx:e_idx], sfreq, bands={'band': TOPOMAP_BAND})['band']
            frames.append(frame_power.mean(axis=0))  # mean over trials -> (n_channels,)
        return np.stack(frames)  # (TOPOMAP_FRAMES, n_channels)

    X_kept = X[:, kept_indices, :]
    per_class = {label: _frames_for(X_kept[y == label]) for label in labels}
    combined = _frames_for(X_kept)

    return {
        'channel_names': kept_names,
        'positions': kept_pos,
        'band': list(TOPOMAP_BAND),
        't_starts': t_starts,
        't_ends': t_ends,
        'per_class': per_class,
        'combined': combined,
    }


def _compute(name: str, subjects: Optional[List[int]] = None) -> Dict[str, Any]:
    registry: AutoDiscoveryRegistry = AutoDiscoveryRegistry()
    registry.discover()
    cls: type = registry.get_dataset_class(name)

    # None means "this class's own first default subject" - a
    # representative, reproducible single-subject sample rather than an
    # arbitrary pick. A full MOABB dataset can take minutes to load every
    # subject, so this stays the fast default until the caller explicitly
    # asks for more (see dataset_analysis's own doc comment).
    if subjects is None:
        probe: BaseDataset = cls()
        subjects = [probe.subjects[0]]

    dataset: BaseDataset = _load_dataset(cls, subjects)
    X, y = dataset.get_data()
    sfreq: float = dataset.sfreq

    quality = check_quality(X, y)
    rel_band_power: Dict[str, np.ndarray] = relative_band_power(X, sfreq)
    psd = compute_psd(X, sfreq)
    correlation: np.ndarray = channel_correlation(X)
    entropy: np.ndarray = spectral_entropy(X, sfreq)
    spatial_power: np.ndarray = channel_power_map(X, sfreq)

    freq_mask = psd.freqs <= PSD_FMAX_HZ
    freqs = psd.freqs[freq_mask]

    # dB (10*log10) is the standard way to read a power spectrum - it keeps
    # the alpha/beta peaks legible on a linear chart axis instead of being
    # flattened by the raw µV²/Hz values' huge dynamic range.
    def _to_db(power: np.ndarray) -> np.ndarray:
        return 10.0 * np.log10(power + 1e-12)

    # Present classes in the dataset's own declared order (e.g. left_hand,
    # right_hand, feet, tongue) rather than alphabetical - that's the order
    # the paradigm actually defines and reads more naturally than np.unique's
    # sort, and it's what every per-class series below is keyed by.
    present: set = set(str(label) for label in np.unique(y))
    labels: List[str] = [c for c in dataset.class_names if c in present] or sorted(present)

    per_class_psd = {
        label: _to_db(psd.psd[y == label][:, :, freq_mask].mean(axis=(0, 1)))
        for label in labels
    }
    per_class_band = {
        label: {band: float(values[y == label].mean()) for band, values in rel_band_power.items()}
        for label in labels
    }
    per_class_entropy = {label: float(entropy[y == label].mean()) for label in labels}

    # ERD/ERS (src/analysis/erds.py) needs a pre-cue baseline window, which
    # only exists if this sample actually captured negative time (before the
    # cue at t=0 - see _sample_subject) - true for most motor-imagery
    # classes here, but not universal (a couple default to no baseline even
    # with tmin=None, and non-MI paradigms may have no cue concept at all),
    # so this is the one section that can legitimately be absent.
    erds_block: Optional[Dict[str, Any]] = None
    if dataset.tmin < 0 <= dataset.tmax:
        # compute_erds's baseline/active windows are seconds *within the
        # loaded array* (0 = first sample), not seconds relative to the
        # cue - dataset.tmin is negative, so -tmin is exactly where t=0
        # (the cue) lands inside that array.
        baseline = (0.0, float(-dataset.tmin))
        active = (float(-dataset.tmin), float(-dataset.tmin + dataset.tmax))
        erds = erds_per_class(X, y, sfreq, baseline=baseline, active=active)
        erds_block = {
            'bands': list(BANDS.keys()),
            'baseline_window': [dataset.tmin, 0.0],
            'active_window': [0.0, dataset.tmax],
            'per_class': {
                label: {band: float(values.mean()) for band, values in bands.items()}
                for label, bands in erds.items()
            },
        }

    topomap_block = _topomap_frames(dataset, X, y, labels)

    return _to_jsonable({
        'dataset': name,
        'sample': {
            'subjects': dataset.subjects,
            'session': dataset.sessions[0] if dataset.sessions else None,
            'n_trials': X.shape[0],
            'n_channels': X.shape[1],
            'n_times': X.shape[2],
            'sfreq': sfreq,
            'channel_names': dataset.channel_names,
            'class_names': labels,
        },
        'quality': {
            'n_bad_trials': quality.n_bad_trials,
            'n_bad_channels': quality.n_bad_channels,
            'class_counts': quality.class_counts,
            'class_balance': quality.class_balance,
        },
        'power_spectrum': {
            'freqs': freqs,
            'per_class': per_class_psd,
        },
        'band_power': {
            'bands': list(BANDS.keys()),
            'overall': {band: float(values.mean()) for band, values in rel_band_power.items()},
            'per_class': per_class_band,
        },
        'erds': erds_block,
        'connectivity': {
            'channel_names': dataset.channel_names,
            'matrix': correlation,
        },
        'spatial': {
            'channel_names': dataset.channel_names,
            'band': [8.0, 30.0],
            'power': spatial_power,
        },
        'entropy': {
            'per_class': per_class_entropy,
        },
        'topomap': topomap_block,
    })


def dataset_analysis(name: str, subjects: Optional[List[int]] = None, force_refresh: bool = False) -> Dict[str, Any]:
    """
    Real, computed statistics for dataset `name` - every number here comes
    straight out of src/analysis (PSD, relative band power, quality,
    ERD/ERS, channel correlation, spectral entropy, spatial band power,
    scalp topography); this function only loads the data and reshapes those
    results for the frontend, it never reimplements any signal processing
    of its own.

    subjects=None (the default) loads just this class's own first subject -
    a fast, representative single-subject sample. An explicit list loads
    exactly those subjects instead (one MOABB epoching pass covering all of
    them, not N separate ones), for whichever subject combination the
    dataset page's own picker is currently showing - every chart on that
    page (not just the topomap) reflects that same selection.

    Loading subjects' raw EEG (MOABB epoching, filtering, resampling) is the
    expensive part - the analysis itself runs in well under a second (see
    the timings in this PR) - so the *result* is cached in Redis (already
    provisioned as the Celery broker, same pattern as
    common/training_progress.py's pub/sub), keyed by both the dataset name
    and the exact subject set. A cache hit is a plain GET instead of a
    multi-second-to-multi-minute reload.
    """
    client: redis.Redis = redis.Redis.from_url(settings.celery_broker_url)
    key = _cache_key(name, subjects)

    if not force_refresh:
        cached: Optional[bytes] = client.get(key)
        if cached is not None:
            return json.loads(cached)

    result = _compute(name, subjects)
    client.set(key, json.dumps(result), ex=_CACHE_TTL_SECONDS)
    return result


def topomap_grid(
    name: str,
    subjects: List[int],
    times: List[float],
    class_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Scalp topography at exact (subject, time) points - the data behind an
    exportable subjects x times grid image (see the frontend's grid-export
    panel, modelled on a plain subjects-by-time-columns topomap figure).

    class_name selects one class's trials; None averages across every trial
    regardless of class, same 'combined' meaning as in dataset_analysis.

    Unlike dataset_analysis's single representative-subject sample, this
    loads every requested subject's real data in one go (BaseDataset already
    accepts a subject list - one MOABB epoching pass, not N separate ones),
    so it can legitimately take minutes for a large subject list; this is
    only ever run on explicit user request, never cached or auto-triggered.
    """
    registry: AutoDiscoveryRegistry = AutoDiscoveryRegistry()
    registry.discover()
    cls: type = registry.get_dataset_class(name)

    dataset: BaseDataset = _load_dataset(cls, subjects)
    X, y = dataset.get_data()
    sfreq: float = dataset.sfreq
    tmin, tmax = float(dataset.tmin), float(dataset.tmax)

    layout = _channel_layout_for(dataset, subjects[0])
    if layout is None:
        raise ValueError(f"{name} has no derivable electrode layout for a topomap.")
    kept_names, kept_indices, kept_pos = layout
    X_kept = X[:, kept_indices, :]
    subjects_per_trial = dataset.subjects_per_trial

    if class_name is not None:
        mask = y == class_name
        X_kept = X_kept[mask]
        subjects_per_trial = subjects_per_trial[mask]

    # A short window centered on each requested time, the same tradeoff
    # _topomap_frames makes elsewhere in this module - a single time instant
    # isn't a meaningful quantity for a Welch band-power estimate.
    window = (tmax - tmin) / TOPOMAP_FRAMES

    # Indexed positionally against `times` (values[subject][i] goes with
    # times[i]), not keyed by a stringified time value - str(0.0) is "0.0"
    # in Python but JS's String(0) is "0", so a float-keyed dict silently
    # never matches on the frontend. None marks a (subject, time) this
    # subject has no data for (time outside their trial window).
    values: Dict[int, List[Optional[List[float]]]] = {}
    for subject in subjects:
        X_subject = X_kept[subjects_per_trial == subject]
        if X_subject.shape[0] == 0:
            continue
        per_time: List[Optional[np.ndarray]] = []
        for t in times:
            s_idx = max(0, int(round((t - window / 2 - tmin) * sfreq)))
            e_idx = min(X_subject.shape[-1], int(round((t + window / 2 - tmin) * sfreq)))
            if e_idx <= s_idx:
                per_time.append(None)
                continue
            frame_power = band_power(X_subject[:, :, s_idx:e_idx], sfreq, bands={'band': TOPOMAP_BAND})['band']
            per_time.append(frame_power.mean(axis=0))
        values[subject] = per_time

    return _to_jsonable({
        'dataset': name,
        'channel_names': kept_names,
        'positions': kept_pos,
        'band': list(TOPOMAP_BAND),
        'class_name': class_name,
        'subjects': list(values.keys()),
        'times': times,
        'values': values,
    })
