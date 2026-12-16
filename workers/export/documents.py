"""
The text files of an exported experiment besides the code: README.md (how to
install, get the data and run it, and where the code comes from), LICENSE (MIT),
requirements.txt and, when the dataset reads local files, .env.example naming
the variables to set (never their values on this machine).
"""
from __future__ import annotations

import inspect
import re
import sys
from dataclasses import dataclass
from datetime import date
from typing import List, Optional

from workers.export.bundle import Provenance

ENGINE_REPOSITORY: str = 'https://github.com/TJ-LOK-TRL/eeg-ai-platform-engine'   # the public release
ENGINE_DOI: str = '10.5281/zenodo.24593679'
PLATFORM_DOI: str = '10.5281/zenodo.24593683'
# As in the public releases' LICENSE: the authors are named in one place, here the README's 'Cite'.
COPYRIGHT: str = '2026 The authors of the EEG-AI platform (see Cite in README.md)'
# The software records' creators, as cited in the paper (APA).
AUTHORS: str = ('Ferreira, T., Pereira, J., Trindade, P., Estrada, S., Bernardino, A., Bernardino, E., '
                'Miragaia, R., Loureiro, P., & Mendes, S.')

# The first web address on a 'Source:' line of the dataset's docstring.
_SOURCE_LINE: re.Pattern[str] = re.compile(r'^\s*Source:.*?(https?://\S+)', re.MULTILINE)


@dataclass(frozen=True)
class DatasetNotes:
    name:      str             # the dataset class
    file:      str             # its file in the folder, e.g. lib/src/datasets/motor_imagery/bci_comp_iv_2a.py
    moabb:     Optional[str]   # the MOABB dataset it downloads, if any
    env:       List[str]       # path variables it reads its files from
    source:    Optional[str]   # where its data comes from, from its docstring's 'Source:' line


def dataset_notes(cls: type, file: str, moabb: Optional[str], env: List[str]) -> DatasetNotes:
    match = _SOURCE_LINE.search(inspect.getdoc(cls) or '')
    return DatasetNotes(name=cls.__name__, file=file, moabb=moabb, env=sorted(env),
                        source=match.group(1) if match else None)


def python_version() -> str:
    return f'{sys.version_info.major}.{sys.version_info.minor}'


def requirements_txt(lines: List[str], unknown: List[str]) -> str:
    """unknown: imported packages whose distribution was not found, to be installed by hand."""
    note = ['', '# Imported too, but the package that provides each was not found where this was exported:',
            '# install it by hand.', *[f'# {package}' for package in unknown]] if unknown else []
    return '\n'.join([
        '# The packages main.py and lib/ import, at the versions this experiment was exported with',
        f'# (Python {python_version()}). Install with: pip install -r requirements.txt',
        *lines,
        *note,
    ]) + '\n'


def env_example(variables: List[str]) -> str:
    return '\n'.join([
        '# Copy this file to .env (next to main.py) and set where the dataset\'s files are.',
        *(f'{name}=' for name in variables),
    ]) + '\n'


def license_text() -> str:
    return f'''MIT License

Copyright (c) {COPYRIGHT}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
'''


def _data_section(notes: DatasetNotes) -> List[str]:
    lines = ['## Data', '']
    if notes.moabb:
        lines += [f'{notes.name} downloads its recordings (MOABB\'s {notes.moabb}) on the first run, to',
                  '`~/mne_data` (set the `MNE_DATA` environment variable to keep them elsewhere). That can',
                  'take a while and several GB; later runs read them from there.']
    elif notes.env:
        lines += [f'{notes.name} reads files you download yourself'
                  + (f', from {notes.source}.' if notes.source else '.'),
                  'Copy `.env.example` to `.env` (next to `main.py`) and set where they are:', '']
        lines += [f'- `{name}`' for name in notes.env]
        lines += ['', f'The class in `{notes.file}` shows what it expects to find there.']
    else:
        lines += [f'{notes.name} makes its data itself: there is nothing to download.']
    if notes.source and not notes.env:
        lines += ['', f'Source of the data: {notes.source}']
    return lines + ['']


def readme(title: str, notes: DatasetNotes, provenance: Provenance, torch_version: Optional[str]) -> str:
    origin = ['`lib/` is the EEG-AI engine\'s code, copied unchanged: only the files this experiment uses.']
    if provenance.commit:
        origin += [f'It was taken from commit `{provenance.commit}` of the engine\'s development repository.']
        if provenance.modified:
            origin += ['', 'These files had changes not yet committed there, and are copied as they were:', '']
            origin += [f'- `{path}`' for path in provenance.modified]
    origin += ['', f'The engine\'s public release: {ENGINE_REPOSITORY}']
    lines = [
        f'# {title}',
        '',
        'An EEG experiment exported from the EEG-AI platform as plain Python. `main.py` builds it',
        'with the engine\'s own classes and runs it; nothing else from the platform is needed.',
        '',
        '| File | What it is |',
        '|---|---|',
        '| `main.py` | The experiment: dataset, preprocessing, evaluation and model. Edit it like any script. |',
        '| `experiment.yaml` | The same experiment as the platform\'s configuration. |',
        '| `lib/` | The part of the EEG-AI engine the experiment uses. |',
        '| `requirements.txt` | The Python packages, at the versions it was exported with. |',
        '| `LICENSE` | MIT. |',
        '',
        '## Install',
        '',
        f'Python {python_version()}, the version it was exported with (others may work):',
        '',
        '```',
        'python -m venv .venv',
        'source .venv/bin/activate        # on Windows: .venv\\Scripts\\activate',
        'pip install -r requirements.txt',
        '```',
        '',
        'On Linux, the torch that pip installs comes with CUDA and uses an NVIDIA GPU when there is one.',
        'On Windows or macOS, or for another CUDA version, first install torch'
        + (f' {torch_version}' if torch_version else '') + ' for your machine',
        '(https://pytorch.org/get-started/previous-versions/), then the requirements. Without a GPU',
        'it runs on the CPU, more slowly.',
        '',
        *_data_section(notes),
        '## Run',
        '',
        '```',
        'python main.py',
        '```',
        '',
        'It prints each subject as it goes and, at the end, the accuracy of each evaluation.',
        '',
        '## Where the code comes from',
        '',
        *origin,
        '',
        f'Exported on {date.today().isoformat()}.',
        '',
        '## Cite',
        '',
        f'{AUTHORS} (2026). *EEG-AI platform engine* (Version 1.0) [Computer software]. Zenodo.',
        f'https://doi.org/{ENGINE_DOI}',
        '',
        f'{AUTHORS} (2026). *EEG-AI platform* (Version 1.0) [Computer software]. Zenodo.',
        f'https://doi.org/{PLATFORM_DOI}',
        '',
    ]
    return '\n'.join(lines)
