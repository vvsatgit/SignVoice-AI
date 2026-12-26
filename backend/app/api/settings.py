"""Settings endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from starlette.concurrency import run_in_threadpool

from ..schemas.models import SettingsUpdate
from ..services.container import Services
from .deps import get_services

router = APIRouter(prefix="/settings", tags=["settings"])


@router.get("")
async def get_settings(services: Services = Depends(get_services)) -> dict:
    return await run_in_threadpool(services.settings.get)


@router.put("")
async def update_settings(payload: SettingsUpdate, services: Services = Depends(get_services)) -> dict:
    patch = payload.model_dump(exclude_unset=True, exclude_none=True)
    return await run_in_threadpool(services.settings.update, patch)
