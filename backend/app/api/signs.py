"""Sign library endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from starlette.concurrency import run_in_threadpool

from ..schemas.models import SignCreate
from ..services.container import Services
from .deps import get_services

router = APIRouter(tags=["signs"])


@router.get("/signs")
async def list_signs(
    q: str = Query(default="", max_length=80),
    services: Services = Depends(get_services),
) -> dict:
    return await run_in_threadpool(services.signs.list_signs, q)


@router.post("/signs", status_code=201)
async def add_sign(payload: SignCreate, services: Services = Depends(get_services)) -> dict:
    item = await run_in_threadpool(
        lambda: services.signs.add_custom_sign(
            name=payload.name,
            meaning=payload.meaning,
            category=payload.category,
            reference_media=payload.reference_media,
        )
    )
    return {"item": item, "message": f"'{item['name']}' was added to the sign library."}
