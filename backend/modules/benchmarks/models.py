from typing import Any, Dict, List, Optional

from sqlalchemy import JSON, Boolean, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.db import Base
from backend.modules.documents.models import DocumentMixin


class BenchmarkConfigRecord(DocumentMixin, Base):
    __tablename__ = 'benchmark_configs'

    # The benchmark YAML's own sections, each entry with the page's id and the
    # saved experiment it was taken from (source, or null):
    #   datasets:   [{id, name, dataset, preprocessing, source}]
    #   models:     [{id, name, model, resource, split, datasets, source}]
    #   evaluation: {EvaluatorClass: {params}}
    datasets: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, nullable=False)
    models: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, nullable=False)
    evaluation: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    seeds: Mapped[List[int]] = mapped_column(JSON, nullable=False)
    output_dir: Mapped[str] = mapped_column(String(500), nullable=False, default='reports/benchmark')
    skip_errors: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    verbose: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    # {gpu_ids, cpu_workers}, or null - mirrors src/benchmark/parallel_config.py's
    # ParallelConfig, itself optional on the engine side (an absent
    # 'parallel:' YAML key means the old fully-sequential runner).
    parallel: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
