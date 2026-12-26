"""Synthetic landmark generators used only by automated tests.

These are not ISL gestures. They create simple, learnable motion patterns so the
pipeline, API and model plumbing can be tested without a webcam or real dataset.
"""

from __future__ import annotations

import math
from pathlib import Path

from ml.dataset import save_sample
from ml.landmarks import normalise_frames

SYNTHETIC_SIGNERS = ("signer-a", "signer-b", "signer-c", "signer-d")


def make_hand(label: str, variant: str, seed: float = 0.0) -> dict:
    points: list[list[float]] = []
    for index in range(21):
        phase = seed * 0.45
        if variant == "A":
            x = 0.55 + 0.012 * index + 0.012 * math.sin(phase + index * 0.65)
            y = 0.35 - 0.017 * index + 0.010 * math.cos(phase * 0.8 + index * 0.5)
            z = 0.020 * math.sin(index * 0.8 + phase)
        elif variant == "B":
            x = 0.45 - 0.013 * index + 0.012 * math.sin(phase * 1.1 + index * 0.6)
            y = 0.65 + 0.015 * index + 0.010 * math.cos(phase * 0.9 + index * 0.7)
            z = -0.020 * math.cos(index * 0.9 + phase)
        else:  # helper left-hand pattern
            x = 0.30 + 0.014 * math.sin(phase + index * 0.9)
            y = 0.55 - 0.019 * index + 0.010 * math.cos(phase + index * 0.4)
            z = 0.015 * math.sin(index * 0.7 + phase)
        points.append([round(x, 5), round(y, 5), round(z, 5)])
    return {"label": label, "landmarks": points}


def make_frame(variant: str, t: float = 0.0) -> dict:
    """Raw landmark frame for a synthetic class ('HELLO', 'WATER', 'CUSTOM')."""
    if variant == "HELLO":
        hands = [make_hand("Right", "A", t)]
    elif variant == "WATER":
        hands = [make_hand("Left", "L", t + 2.0), make_hand("Right", "B", t)]
    elif variant == "CUSTOM":
        hands = [make_hand("Left", "L", t * 0.5)]
    else:
        hands = []
    return {"hands": hands, "pose": [], "face": []}


def empty_frame() -> dict:
    return {"hands": [], "pose": [], "face": []}


def make_sample_frames(variant: str, count: int = 30) -> list[dict]:
    return [make_frame(variant, t=index * 0.4) for index in range(count)]


def make_feature_sequence(variant: str, frames: int = 30) -> list[list[float]]:
    return normalise_frames(make_sample_frames(variant, frames)).tolist()


def save_synthetic_sample(
    dataset_dir: str | Path,
    *,
    label: str,
    signer_id: str,
    index: int = 0,
    variant: str | None = None,
    frames: int = 30,
) -> dict:
    variant = (variant or label).upper()
    raw_frames = []
    for frame_index in range(frames):
        # Slight per-sample variation keeps the synthetic data from being identical.
        raw_frames.append(make_frame(variant, t=frame_index * 0.4 + index * 7.3))
    return save_sample(
        dataset_dir,
        label=label,
        features=normalise_frames(raw_frames),
        signer_id=signer_id,
        session_id=f"session-{signer_id}",
        frames_per_second=12,
        source="pytest-synthetic",
    )


def build_synthetic_dataset(dataset_dir: str | Path, samples_per_signer_per_label: int = 2) -> int:
    """4 synthetic signers x 2 labels -> grouped train/val/test splitting works."""
    total = 0
    for signer_index, signer in enumerate(SYNTHETIC_SIGNERS):
        for label in ("HELLO", "WATER"):
            for repeat in range(samples_per_signer_per_label):
                save_synthetic_sample(
                    dataset_dir,
                    label=label,
                    signer_id=signer,
                    index=signer_index * 100 + repeat,
                )
                total += 1
    return total
