"""FastAPI application entry point for SignVoice AI."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from ml.inference import ModelNotTrainedError

from . import __version__
from .api import dataset, history, sentence, settings, signs, system
from .config import AppConfig
from .services.container import build_services
from .utils.exceptions import ConflictError, NotFoundError
from .websocket import routes as websocket_routes

logger = logging.getLogger("signvoice")


def _configure_logging(level: str) -> None:
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=getattr(logging, level.upper(), logging.INFO),
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    else:
        logging.getLogger("signvoice").setLevel(getattr(logging, level.upper(), logging.INFO))


def create_app(config: AppConfig | None = None) -> FastAPI:
    """Create the FastAPI application. Tests call this with an isolated config."""
    config = config or AppConfig.from_env()
    config.ensure_directories()
    _configure_logging(config.log_level)
    services = build_services(config)

    app = FastAPI(
        title="SignVoice AI API",
        description=(
            "Real-time Indian Sign Language landmark recognition, sentence generation and "
            "conversation history. Recognition uses a locally trained LSTM model."
        ),
        version=__version__,
        docs_url="/docs" if config.enable_docs else None,
        redoc_url="/redoc" if config.enable_docs else None,
        openapi_url="/openapi.json" if config.enable_docs else None,
    )
    app.state.services = services
    app.state.config = config
    app.state.started_at = time.time()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(config.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --------------------------------------------------------- error handlers
    @app.exception_handler(ValueError)
    async def _value_error(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc) or "Invalid request."})

    @app.exception_handler(NotFoundError)
    async def _not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": exc.message})

    @app.exception_handler(FileNotFoundError)
    async def _file_not_found(_: Request, exc: FileNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc) or "File not found."})

    @app.exception_handler(ConflictError)
    async def _conflict(_: Request, exc: ConflictError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": exc.message})

    @app.exception_handler(ModelNotTrainedError)
    async def _not_trained(_: Request, exc: ModelNotTrainedError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        if errors:
            first = errors[0]
            location = ".".join(str(part) for part in first.get("loc", ()) if part not in {"body", "query"})
            message = first.get("msg", "Validation failed")
            detail = f"{location}: {message}" if location else message
        else:
            detail = "Validation failed."
        return JSONResponse(status_code=422, content={"detail": detail, "errors": jsonable_errors(errors)})

    # ----------------------------------------------------------------- routes
    app.include_router(system.router, prefix="/api")
    app.include_router(signs.router, prefix="/api")
    app.include_router(dataset.router, prefix="/api")
    app.include_router(sentence.router, prefix="/api")
    app.include_router(history.router, prefix="/api")
    app.include_router(settings.router, prefix="/api")
    app.include_router(websocket_routes.router)

    # ----------------------------------------------- optional built frontend
    frontend_dist = Path(config.frontend_dist).resolve()

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_frontend(full_path: str):
        if full_path.startswith("api/") or full_path.startswith("ws/"):
            return JSONResponse(status_code=404, content={"detail": "Not Found"})
        index = frontend_dist / "index.html"
        if not index.is_file():
            return JSONResponse(
                status_code=404,
                content={
                    "detail": (
                        "Frontend build not found. Run 'npm run dev' in frontend/ for development, "
                        "or 'npm run build' to serve it from this backend."
                    )
                },
            )
        if full_path:
            candidate = (frontend_dist / full_path).resolve()
            try:
                candidate.relative_to(frontend_dist)
            except ValueError:
                candidate = None
            if candidate is not None and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(index)

    logger.info("SignVoice AI backend initialised. Data dir: %s", config.data_dir)
    return app


def jsonable_errors(errors: list[dict]) -> list[dict]:
    """Keep validation errors JSON-safe (remove non-serialisable context values)."""
    cleaned: list[dict] = []
    for error in errors:
        item = {key: value for key, value in error.items() if key in {"loc", "msg", "type"}}
        item["loc"] = [str(part) for part in item.get("loc", ())]
        cleaned.append(item)
    return cleaned


# Uvicorn entry point: `uvicorn app.main:app --reload --port 8000` from backend/.
app = create_app()


__all__ = ["app", "create_app"]
