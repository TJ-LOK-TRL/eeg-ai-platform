from typing import Annotated, List

from fastapi import APIRouter, Depends

from backend.core.dependencies import DbSession
from backend.modules.auth.dependencies import CurrentUser
from backend.modules.benchmarks.models import BenchmarkConfigRecord
from backend.modules.benchmarks.schemas import BenchmarkDetail, BenchmarkSummary, SaveBenchmarkRequest
from backend.modules.benchmarks.service import BenchmarkService

# Saved benchmark configs only - running one is a Run (see modules/runs).
router: APIRouter = APIRouter(prefix='/api/benchmarks', tags=['benchmarks'])


def _benchmarks(db: DbSession) -> BenchmarkService:
    return BenchmarkService(db)


Benchmarks = Annotated[BenchmarkService, Depends(_benchmarks)]


@router.get('', response_model=List[BenchmarkSummary])
def list_benchmarks(user: CurrentUser, benchmarks: Benchmarks) -> List[BenchmarkConfigRecord]:
    return benchmarks.list(user)


@router.get('/{benchmark_id}', response_model=BenchmarkDetail)
def get_benchmark(benchmark_id: int, user: CurrentUser, benchmarks: Benchmarks) -> BenchmarkConfigRecord:
    return benchmarks.get(user, benchmark_id)


@router.post('', response_model=BenchmarkSummary, status_code=201)
def create_benchmark(req: SaveBenchmarkRequest, user: CurrentUser, benchmarks: Benchmarks) -> BenchmarkConfigRecord:
    return benchmarks.create(user, req)


@router.put('/{benchmark_id}', response_model=BenchmarkSummary)
def update_benchmark(benchmark_id: int, req: SaveBenchmarkRequest, user: CurrentUser, benchmarks: Benchmarks) -> BenchmarkConfigRecord:
    return benchmarks.update(user, benchmark_id, req)


@router.delete('/{benchmark_id}', status_code=204)
def delete_benchmark(benchmark_id: int, user: CurrentUser, benchmarks: Benchmarks) -> None:
    benchmarks.delete(user, benchmark_id)
