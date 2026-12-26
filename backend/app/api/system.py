"""Health, model status, training and evaluation endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from starlette.concurrency import run_in_threadpool

from ml.evaluate_model import evaluate_saved_model
from ml.inference import ModelNotTrainedError

from .. import __version__
from ..schemas.models import TrainingRequest
from ..services.container import Services
from .deps import get_services

router = APIRouter(tags=["system"])


@router.get("/model/report")
def saved_report(services: Services = Depends(get_services)):
    import json
    from ml.inference import HISTORY_FILENAME, METRICS_FILENAME
    root = services.config.model_dir
    if not (root / METRICS_FILENAME).is_file():
        return {}
    return {key: json.loads((root / name).read_text(encoding="utf8"))
            for key, name in (("history", HISTORY_FILENAME), ("metrics", METRICS_FILENAME))
            if (root / name).is_file()}


@router.get("/health")
async def health(services: Services = Depends(get_services)) -> dict:
    model_status = await run_in_threadpool(services.model.status)
    stats = await run_in_threadpool(services.dataset.stats)
    return {
        "status": "ok",
        "service": "SignVoice AI backend",
        "version": __version__,
        "database_ok": services.db.ping(),
        "model_loaded": bool(model_status.get("trained")),
        "model_message": model_status.get("message"),
        "dataset_samples": stats.get("total_samples", 0),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


@router.get("/model/status")
async def model_status(services: Services = Depends(get_services)) -> dict:
    return await run_in_threadpool(services.model.status)


@router.post("/model/train", status_code=202)
async def start_training(
    payload: TrainingRequest | None = None,
    services: Services = Depends(get_services),
) -> dict:
    params = (payload or TrainingRequest()).model_dump()
    # start() validates the dataset and raises ValueError / TrainingBusyError.
    state = await run_in_threadpool(services.training.start, params)
    return state


@router.get("/training/status")
async def training_status(services: Services = Depends(get_services)) -> dict:
    return services.training.get_state()


@router.get("/training/progress")
async def training_progress(services: Services = Depends(get_services)) -> dict:
    return services.training.get_state()


@router.post("/training/cancel")
async def cancel_training(services: Services = Depends(get_services)) -> dict:
    return services.training.cancel()


@router.post("/model/evaluate")
async def evaluate_model(services: Services = Depends(get_services)) -> dict:
    status = await run_in_threadpool(services.model.status)
    if not status.get("trained"):
        raise ModelNotTrainedError(status.get("message") or "Model not trained.")
    metrics = await run_in_threadpool(
        evaluate_saved_model, services.config.model_dir, services.config.dataset_dir
    )
    return metrics
