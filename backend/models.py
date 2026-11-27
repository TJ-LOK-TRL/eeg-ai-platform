"""
Imports every ORM model, so that `Base.metadata` describes the whole schema
- what Alembic compares migrations against, and what the CLI walks to find
every user-owned table. A new model module must be added here.
"""

from backend.core.db import Base
from backend.modules.auth.models import User, UserSession
from backend.modules.benchmarks.models import BenchmarkConfigRecord
from backend.modules.experiments.models import ExperimentRecord
from backend.modules.fragments.models import FragmentModelRecord
from backend.modules.preprocessing.models import PreprocessingPipelineRecord
from backend.modules.runs.models import Run

__all__ = [
    'Base',
    'User',
    'UserSession',
    'BenchmarkConfigRecord',
    'ExperimentRecord',
    'FragmentModelRecord',
    'PreprocessingPipelineRecord',
    'Run',
]
