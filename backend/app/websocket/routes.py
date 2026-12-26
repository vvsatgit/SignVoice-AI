"""WebSocket endpoints for live recognition and training progress."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from ml.inference import ModelNotTrainedError
from ml.landmarks import FEATURE_VERSION, SEQ_LEN, TARGET_FPS, hand_count, normalise_frame
from ml.sequence_recognizer import ContinuousSignRecognizer, RecognizerConfig

from ..schemas.models import LandmarkFrame
from ..services.container import Services

logger = logging.getLogger("signvoice.websocket")
router = APIRouter()


# ----------------------------------------------------------------- recognition
def _build_recognizer(services: Services, seq_len: int = SEQ_LEN) -> ContinuousSignRecognizer:
    settings = services.settings.get()
    config = RecognizerConfig.from_seconds(
        seq_len=seq_len,
        confidence_threshold=float(settings.get("confidence_threshold", 0.70)),
        min_stable_seconds=float(settings.get("min_stable_seconds", 0.45)),
        release_seconds=float(settings.get("release_seconds", 0.45)),
        sentence_pause_seconds=float(settings.get("sentence_pause_seconds", 2.0)),
        smoothing_window=int(settings.get("smoothing_window", 5)),
        prediction_fps=TARGET_FPS,
    )
    return ContinuousSignRecognizer(config)


def _config_payload(recognizer: ContinuousSignRecognizer) -> dict[str, Any]:
    config = recognizer.config
    return {
        "confidence_threshold": config.confidence_threshold,
        "smoothing_window": config.smoothing_window,
        "min_stable_predictions": config.min_stable_predictions,
        "release_predictions": config.release_predictions,
        "sentence_pause_predictions": config.sentence_pause_predictions,
        "prediction_fps": config.prediction_fps,
        "seq_len": config.seq_len,
    }


def _apply_config(recognizer: ContinuousSignRecognizer, payload: dict[str, Any]) -> None:
    fps = TARGET_FPS
    threshold = payload.get("confidence_threshold")
    if threshold is not None:
        value = float(threshold)
        if not (0.3 <= value <= 0.99):
            raise ValueError("confidence_threshold must be between 0.3 and 0.99.")
        recognizer.update_config(confidence_threshold=value)
    for key, config_key in (
        ("min_stable_seconds", "min_stable_predictions"),
        ("release_seconds", "release_predictions"),
        ("sentence_pause_seconds", "sentence_pause_predictions"),
    ):
        if payload.get(key) is not None:
            value = float(payload[key])
            if not (0.1 <= value <= 10.0):
                raise ValueError(f"{key} must be between 0.1 and 10 seconds.")
            recognizer.update_config(**{config_key: max(1, int(round(value * fps)))})
    if payload.get("smoothing_window") is not None:
        recognizer.update_config(smoothing_window=int(payload["smoothing_window"]))


async def _send_error(websocket: WebSocket, message: str, code: str = "error") -> None:
    await websocket.send_json({"type": "error", "code": code, "message": message})


async def _model_status(services: Services) -> dict[str, Any]:
    return await asyncio.to_thread(services.model.status)


@router.websocket("/ws/recognition")
async def recognition_socket(websocket: WebSocket) -> None:
    """Real-time landmark frames in, smoothed predictions and sign commits out.

    Client messages (JSON):
      {"type": "frame", "frame": {"hands": [...], "pose": [...], "face": [...]}}
      {"type": "config", "confidence_threshold": 0.7, "sentence_pause_seconds": 2.0, ...}
      {"type": "reset"}   {"type": "undo"}   {"type": "ping"}
    """
    await websocket.accept()
    services: Services = websocket.app.state.services
    session_id = f"rec-{id(websocket)}"
    logger.info("Recognition WebSocket connected: %s", session_id)
    status = await _model_status(services)
    seq_len = int(status["seq_len"]) if status.get("trained") and status.get("seq_len") else SEQ_LEN
    recognizer = _build_recognizer(services, seq_len)
    status_checked_at = time.monotonic()
    try:
        await websocket.send_json(
            {
                "type": "status",
                "model_loaded": bool(status.get("trained")),
                "model_message": status.get("message"),
                "labels": list(status.get("labels") or []),
                "seq_len": seq_len,
                "feature_version": FEATURE_VERSION,
                "config": _config_payload(recognizer),
                "session_id": session_id,
            }
        )
        while True:
            raw = await websocket.receive_text()
            try:
                message = json.loads(raw)
            except json.JSONDecodeError:
                await _send_error(websocket, "Message must be valid JSON.", "invalid_json")
                continue
            if not isinstance(message, dict):
                await _send_error(websocket, "Message must be a JSON object.", "invalid_message")
                continue
            kind = message.get("type")

            if kind == "frame":
                try:
                    frame = LandmarkFrame.model_validate(message.get("frame") or {})
                except ValidationError as exc:
                    await _send_error(
                        websocket,
                        f"Invalid landmark frame: {exc.errors()[0].get('msg', 'validation failed')}",
                        "invalid_frame",
                    )
                    continue

                now = time.monotonic()
                if now - status_checked_at >= 1.0:
                    status = await _model_status(services)
                    status_checked_at = now
                    new_seq_len = (
                        int(status["seq_len"]) if status.get("trained") and status.get("seq_len") else SEQ_LEN
                    )
                    if new_seq_len != recognizer.config.seq_len:
                        # The model was retrained with a different window length.
                        old_tokens = list(recognizer.tokens)
                        recognizer = _build_recognizer(services, new_seq_len)
                        recognizer.tokens = old_tokens

                features = normalise_frame(frame.model_dump())
                hands = hand_count(features)
                sequence = recognizer.add_frame(features) if hands else None

                probabilities = None
                labels: list[str] | None = None
                model_error: str | None = None
                if sequence is not None and hands > 0 and status.get("trained"):
                    try:
                        prediction = await asyncio.to_thread(services.model.predict, sequence)
                        labels = list(prediction["labels"])
                        probability_map = prediction["probabilities"]
                        probabilities = [float(probability_map.get(label, 0.0)) for label in labels]
                    except ModelNotTrainedError as exc:
                        model_error = str(exc)
                        status = await _model_status(services)
                    except Exception as exc:  # noqa: BLE001 - report to client and keep the socket alive
                        logger.exception("Prediction failed in session %s", session_id)
                        model_error = f"Prediction failed: {exc}"

                released = None
                segment = recognizer.short_segment() if not hands and status.get("trained") else None
                if segment is not None:
                    try:
                        import numpy as np
                        from ml.preprocessing import resample_sequence
                        crops = np.stack([resample_sequence(segment[i:], recognizer.buffer_size)
                                          for i in range(3)])
                        scores = await asyncio.to_thread(services.model.predict_batch, crops)
                        released = recognizer.finish_segment(scores, status["labels"])
                    except Exception as exc:
                        model_error = f"Release prediction failed: {exc}"
                update = recognizer.update(
                    probabilities,
                    labels=labels,
                    has_hands=hands > 0,
                    hand_count=hands,
                )
                if released:
                    update.committed_token, update.confidence = released
                    update.prediction_label = update.committed_token
                    update.confident = True
                payload = {
                    "type": "prediction",
                    **update.to_dict(),
                    "model_loaded": bool(status.get("trained")),
                    "model_message": status.get("message"),
                    "feature_version": FEATURE_VERSION,
                    "timestamp": time.time(),
                }
                if model_error:
                    payload["model_error"] = model_error
                await websocket.send_json(payload)

            elif kind == "config":
                try:
                    _apply_config(recognizer, message)
                except (TypeError, ValueError) as exc:
                    await _send_error(websocket, f"Invalid configuration: {exc}", "invalid_config")
                    continue
                await websocket.send_json({"type": "config_applied", "config": _config_payload(recognizer)})

            elif kind == "reset":
                recognizer.reset()
                await websocket.send_json({"type": "reset", "tokens": [], "config": _config_payload(recognizer)})

            elif kind == "undo":
                tokens = recognizer.undo_last()
                await websocket.send_json(
                    {"type": "undo", "tokens": tokens, "sentence_complete": False, "committed_token": None}
                )

            elif kind == "ping":
                await websocket.send_json({"type": "pong", "timestamp": time.time()})

            else:
                await _send_error(websocket, f"Unsupported message type: {kind!r}.", "unsupported_type")

    except WebSocketDisconnect:
        logger.info("Recognition WebSocket disconnected: %s", session_id)
    except Exception:  # noqa: BLE001 - log and close the broken socket
        logger.exception("Recognition WebSocket failed: %s", session_id)
        try:
            await websocket.close(code=1011)
        except RuntimeError:
            pass


# -------------------------------------------------------------------- training
@router.websocket("/ws/training")
async def training_socket(websocket: WebSocket) -> None:
    """Push training job state whenever it changes (polled every 0.4 seconds)."""
    await websocket.accept()
    services: Services = websocket.app.state.services
    last_fingerprint: tuple | None = None
    try:
        while True:
            state = services.training.get_state()
            fingerprint = (
                state.get("job_id"),
                state.get("status"),
                state.get("progress"),
                state.get("stage"),
                state.get("epoch"),
                state.get("message"),
                len(state.get("logs") or []),
                state.get("finished_at"),
            )
            if fingerprint != last_fingerprint:
                await websocket.send_json({"type": "training_update", **state})
                last_fingerprint = fingerprint
            try:
                incoming = await asyncio.wait_for(websocket.receive_text(), timeout=0.4)
                if incoming == "ping":
                    await websocket.send_json({"type": "pong", "timestamp": time.time()})
                elif incoming == "cancel":
                    services.training.cancel()
            except asyncio.TimeoutError:
                continue
    except WebSocketDisconnect:
        logger.info("Training WebSocket disconnected.")
    except Exception:  # noqa: BLE001
        logger.exception("Training WebSocket failed.")
        try:
            await websocket.close(code=1011)
        except RuntimeError:
            pass
