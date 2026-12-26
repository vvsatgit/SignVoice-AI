"""Conversation history endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Query, Response
from starlette.concurrency import run_in_threadpool

from ..schemas.models import HistoryCreate, HistoryUpdate
from ..services.container import Services
from .deps import get_services

router = APIRouter(prefix="/history", tags=["history"])


@router.get("")
async def list_history(
    q: str = Query(default="", max_length=100),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    services: Services = Depends(get_services),
) -> dict:
    return await run_in_threadpool(lambda: services.history.list(query=q, limit=limit, offset=offset))


@router.post("", status_code=201)
async def add_history(payload: HistoryCreate, services: Services = Depends(get_services)) -> dict:
    record = await run_in_threadpool(
        lambda: services.history.add(
            tokens=payload.tokens,
            generated_sentence=payload.generated_sentence,
            final_sentence=payload.final_sentence,
            confidence=payload.confidence,
            language=payload.language,
            model_version=services.model.status().get("trained_at"),
        )
    )
    return {"item": record}


@router.get("/stats")
async def history_stats(services: Services = Depends(get_services)) -> dict:
    return await run_in_threadpool(services.history.stats)


@router.get("/export.csv")
async def export_history(services: Services = Depends(get_services)) -> Response:
    content = await run_in_threadpool(services.history.export_csv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="signvoice_history_{stamp}.csv"'},
    )


@router.delete("")
async def clear_history(services: Services = Depends(get_services)) -> dict:
    deleted = await run_in_threadpool(services.history.clear)
    return {"deleted": deleted}


@router.patch("/{record_id}")
async def update_history(
    record_id: int,
    payload: HistoryUpdate,
    services: Services = Depends(get_services),
) -> dict:
    patch = payload.model_dump(exclude_unset=True, exclude_none=True)
    record = await run_in_threadpool(
        lambda: services.history.update(
            record_id,
            final_sentence=patch.get("final_sentence"),
            language=patch.get("language"),
        )
    )
    return {"item": record}


@router.delete("/{record_id}")
async def delete_history(record_id: int, services: Services = Depends(get_services)) -> dict:
    await run_in_threadpool(services.history.delete, record_id)
    return {"deleted": True, "id": record_id}
