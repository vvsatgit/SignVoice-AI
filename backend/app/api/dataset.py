"""Dataset statistics and landmark sample endpoints."""

from __future__ import annotations

from typing import Literal
from fastapi import APIRouter, Depends, Query
from starlette.concurrency import run_in_threadpool

from ..schemas.models import SampleCreate, SampleResponse
from ..services.container import Services
from ..utils.exceptions import NotFoundError
from .deps import get_services

router = APIRouter(tags=["dataset"])


@router.get("/dataset/stats")
async def dataset_stats(collection: Literal["all","include","local"]="all", services: Services = Depends(get_services)) -> dict:
    return await run_in_threadpool(services.dataset.stats, collection)


@router.get("/dataset/samples")
async def dataset_samples(
    label: str | None = Query(default=None, max_length=30),
    services: Services = Depends(get_services),
) -> dict:
    items = await run_in_threadpool(services.dataset.list_samples, label)
    return {"items": items, "total": len(items)}


@router.post("/dataset/samples", response_model=SampleResponse, status_code=201)
async def add_sample(payload: SampleCreate, services: Services = Depends(get_services)) -> dict:
    def _save() -> dict:
        record = services.dataset.add_sample(payload)
        # A newly typed label becomes a custom sign so it appears in the library.
        services.signs.ensure_sign(record["label"])
        return {"sample": record, "stats": services.dataset.stats()}

    return await run_in_threadpool(_save)


@router.delete("/dataset/samples/{sample_id}")
async def delete_sample(sample_id: str, services: Services = Depends(get_services)) -> dict:
    deleted = await run_in_threadpool(services.dataset.delete_sample, sample_id)
    if not deleted:
        raise NotFoundError(f"Sample '{sample_id}' was not found.")
    stats = await run_in_threadpool(services.dataset.stats)
    return {"deleted": True, "sample_id": sample_id, "stats": stats}


@router.get("/dataset/preview/{sample_id}")
def preview(sample_id: str, services: Services = Depends(get_services)):
    from ml.dataset import load_samples
    for sample in load_samples(services.config.dataset_dir):
        if sample.sample_id == sample_id:
            return {"label":sample.label,"frames":sample.features[:, :128].tolist()}
    raise NotFoundError("Recording unavailable.")
