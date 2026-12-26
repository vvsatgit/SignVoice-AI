"""Sentence generation endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from ml.sentence_generator import generate_sentence

from ..schemas.models import SentenceRequest

router = APIRouter(tags=["sentence"])


@router.post("/sentence/generate")
async def generate(payload: SentenceRequest) -> dict:
    return generate_sentence(payload.tokens, payload.language)
